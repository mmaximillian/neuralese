"""Stage 0, Phi-4-mini only. Usage: .venv/bin/python experiments/event_boundary/stage0.py [--smoke]
Train picks layers, val scores the gates, test rows are never loaded. Resumable from raw_stage0.jsonl."""
import argparse, collections, gc, json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

GB_LAYERS, GX_LAYERS = (8, 12, 16, 20, 24), (8, 10, 12, 14, 16, 20, 24)
LOCKED = ("SPEC.md", "build_data.py", "common.py", "stage0.py", "gates0.py")
KINDS = [("detected", None), ("uniform", None), ("true_ends", None)] + [(k, s) for k in ("random_mid", "random_ends") for s in C.SEEDS]


def extract(mx, model, tok, stories, lang, layers, tmp, tag):
    """Save the hidden vectors ENTERING each layer for story tokens; return per-story token info and surprisal."""
    from mlx_lm.models.base import create_attention_mask
    m, info = model.model, {}
    store = {r: {} for r in layers}
    for st in stories:
        C.check_time()
        ids, s, off = C.tokenize_story(tok, st[lang])
        x = mx.array([ids]); h = m.embed_tokens(x); mask = create_attention_mask(h, None)
        for li, ly in enumerate(m.layers):
            if li in store: store[li][st["story"]] = np.array(h[0, s:].astype(mx.float32)).astype(np.float16)
            h = ly(h, mask, None)
        z, nll = m.norm(h), []
        for a in range(0, len(ids) - 1, 32):
            b = min(a + 32, len(ids) - 1)
            lg = (m.embed_tokens.as_linear(z[:, a:b]) if model.args.tie_word_embeddings else model.lm_head(z[:, a:b])).astype(mx.float32)
            t = x[:, a + 1:b + 1, None]
            nll.append(np.array((mx.logsumexp(lg, -1) - mx.take_along_axis(lg, t, -1)[..., 0])[0]))
        surp = np.concatenate(nll)[s - 1:]
        assert len(surp) == len(ids) - s
        info[st["story"]] = {"ids": ids[s:], "off": off, "surp": surp.tolist()}
        C.check_mem(mx, "extract"); mx.clear_cache()
    for r in layers: np.savez(tmp / f"{tag}_{lang}_L{r}.npz", **store[r])
    return info


def generate(mx, model, tok, specs, raw_path, done, bs=16):
    """spec: ids, p0, n, meta, and either (layer, pos, vecs) or `allow` (attention restricted to chosen story tokens)."""
    from mlx_lm.models.base import create_attention_mask
    from mlx_lm.models.cache import make_prompt_cache
    m = model.model
    todo = collections.defaultdict(list)
    for s in specs:
        if s["meta"]["key"] not in done: todo[(len(s["ids"]), s.get("layer"), "allow" in s)].append(s)
    stops = {tok.eos_token_id, 200020, 199999}
    n = 0
    with open(raw_path, "a") as f:
        for (L, layer, blocked), group in todo.items():
            for g0 in range(0, len(group), bs):
                C.check_time()
                b = group[g0:g0 + bs]
                cache = make_prompt_cache(model)
                h = m.embed_tokens(mx.array([s["ids"] for s in b]))
                vis = None
                if blocked:      # positions after the story may see only the chosen story tokens
                    vis = np.ones((len(b), L), bool)
                    full = np.repeat(np.tril(np.ones((L, L), bool))[None], len(b), 0)
                    for j, s in enumerate(b):
                        e = s["p0"] + s["n"]
                        vis[j, s["p0"]:e] = False; vis[j, [s["p0"] + p for p in s["allow"]]] = True
                        full[j, e:] &= vis[j]
                    mask = mx.array(full[:, None])
                else: mask = create_attention_mask(h, cache[0])
                for li, (ly, c) in enumerate(zip(m.layers, cache)):
                    if layer is not None and li == layer:
                        a = np.array(h.astype(mx.float32))
                        for j, s in enumerate(b):
                            assert all(t == C.GAP_ID for t in s["ids"][s["p0"]:s["p0"] + s["n"]]), "real story token in a state arm"
                            a[j, [s["p0"] + p for p in s["pos"]]] = s["vecs"].astype(np.float32)
                        h = mx.array(a).astype(h.dtype)
                    h = ly(h, mask, c)
                head = lambda z: m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z)
                y = mx.argmax(head(m.norm(h[:, -1:])), -1); seq = [y]; mx.eval(y)
                # Stop once every row has a stop token or a finished first line; the saved text cannot change after that.
                over = lambda ids: any(x in stops for x in ids) or "\n" in tok.decode(ids).strip()
                for t in range(C.MAX_NEW - 1):
                    if all(over(r) for r in np.array(mx.concatenate(seq, 1)).tolist()): break
                    h = m.embed_tokens(y)
                    if blocked:
                        row = np.concatenate([vis, np.ones((len(b), t + 1), bool)], 1)
                        mask = mx.array(row[:, None, None])
                    else: mask = create_attention_mask(h, cache[0])
                    for ly, c in zip(m.layers, cache): h = ly(h, mask, c)
                    y = mx.argmax(head(m.norm(h)), -1); seq.append(y); mx.eval(y)
                out = np.array(mx.concatenate(seq, 1))
                for j, s in enumerate(b):
                    ids = out[j].tolist()
                    cut = next((i for i, x in enumerate(ids) if x in stops), len(ids))
                    txt = tok.decode(ids[:cut]).strip().split("\n")[0].strip()
                    q = s["q"]
                    f.write(json.dumps({**s["meta"], "raw_output": txt, "golds": q["golds"], "foil": q["foil"], "answer_es": q["answer_es"],
                                        "template": q["template"], "answer": q["answer"], **C.grade(txt, q["golds"], q["foil"], q["answer_es"], q["foil_es"])}, ensure_ascii=False) + "\n")
                f.flush()
                n += len(b)
                C.check_mem(mx, f"gen {n}", log=n % 800 < bs); del cache, h, seq, mask; mx.clear_cache()


def choose_prompt(path):
    """Fixed rule: B replaces A only if B's best-layer English-only score on Phi's own Spanish states is >= 5 points
    higher and English text stays >= 80%."""
    d = collections.defaultdict(list)
    for r in map(json.loads, open(path)): d[r["prompt"], r["arm"], r["lang"], r["layer"]].append(r["correct"])
    s = {k: float(np.mean(v)) for k, v in d.items()}
    top = {p: max(v for k, v in s.items() if k[0] == p and k[1] == "own_all") for p in "AB"}
    pick = "B" if top["B"] - top["A"] >= 0.05 - 1e-9 and s["B", "text", "en", None] >= 0.8 else "A"
    return {"prompt": pick, "scores": {"|".join(map(str, k)): v for k, v in s.items()}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--pilot", action="store_true"); a = ap.parse_args()
    out = C.HERE / ("out_smoke" if a.smoke else "out"); tmp = out / "states"; tmp.mkdir(parents=True, exist_ok=True)
    if not a.smoke: C.verify_lock(LOCKED)
    raw, tag = out / ("raw_pilot.jsonl" if a.pilot else "raw_stage0.jsonl"), out / ("run_id_pilot.json" if a.pilot else "run_id.json")
    if not a.pilot: PROMPT = json.loads((out / "prompt_choice.json").read_text())["prompt"]
    h = C.code_hashes(LOCKED)
    if raw.exists(): assert json.loads(tag.read_text()) == h, "existing output came from different code; refusing to touch it"
    tag.write_text(json.dumps(h))
    done = {json.loads(l)["key"] for l in open(raw)} if raw.exists() else set()
    data = C.load_rows(("train",) if a.pilot else ("train", "val"), a.smoke)
    if a.pilot: data = {"train": data["train"]}
    with C.gpu_lock():
        import mlx.core as mx
        from mlx_lm import load
        mx.set_memory_limit(C.MEM_LIMIT); mx.set_cache_limit(C.CACHE_LIMIT)
        model = tok = None
        try:
            model, tw = load(C.PHI); tok = tw._tokenizer
            C.check_mem(mx, "loaded", True)
            assert tok(" _", add_special_tokens=False)["input_ids"] == [C.GAP_ID]
            enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
            pre = enc(C.PRE)
            info = {(sp, lg): extract(mx, model, tok, data[sp], lg, sorted(set(GB_LAYERS + GX_LAYERS)), tmp, sp) for sp in data for lg in ("en", "es")}
            (out / ("tokens_pilot.json" if a.pilot else "tokens_stage0.json")).write_text(json.dumps({f"{s}_{l}": v for (s, l), v in info.items()}))

            def make(sp, st, q, arm, **k):
                pr = k.get("prompt") or PROMPT
                meta = {"id": q["id"], "story": st["story"], "split": sp, "arm": arm, "layer": k.get("layer"), "k": k.get("k"),
                        "seed": k.get("seed"), "positions": k.get("pos", k.get("allow")) if arm != "own_all" else None, "lang": k.get("lang"), "wrong_story_id": k.get("wrong"), "prompt": pr}
                meta["key"] = "|".join(str(meta[x]) for x in ("id", "arm", "lang", "layer", "k", "seed", "prompt"))
                suf = enc(C.SUFFIX[pr].format(q=q["question"]))
                s = {"q": q, "meta": meta}
                if arm == "blind": s["ids"] = enc(C.BLIND) + suf; return s
                body = k["body"]
                s.update(ids=pre + (body if "vecs" not in k else [C.GAP_ID] * len(body)) + suf, p0=len(pre), n=len(body))
                for x in ("layer", "pos", "vecs", "allow"):
                    if x in k: s[x] = k[x]
                return s

            if a.pilot:
                specs = []
                for r in (None, 8, 10, 12, 14, 16):
                    v = np.load(tmp / f"train_es_L{r}.npz") if r else None
                    for st in data["train"]:
                        for q in st["questions"]:
                            for pr in "AB":
                                for lg in (("en", "es") if r is None else ("es",)):
                                    body = info["train", lg][st["story"]]["ids"]
                                    specs.append(make("train", st, q, "text", lang=lg, body=body, prompt=pr) if r is None else
                                                 make("train", st, q, "own_all", lang=lg, layer=r, body=body, pos=list(range(len(body))), vecs=v[st["story"]], prompt=pr))
                generate(mx, model, tok, specs, raw, done)
                c = choose_prompt(raw); (out / "prompt_choice.json").write_text(json.dumps(c, indent=1)); print(json.dumps(c), flush=True)
            for sp in (() if a.pilot else ("train", "val")):
                S = data[sp]
                specs = []
                for i, st in enumerate(S):
                    wrong = C.wrong_story(S, i, strict=not a.smoke)
                    for q in st["questions"]:
                        for lg in ("en", "es"): specs.append(make(sp, st, q, "text", lang=lg, body=info[sp, lg][st["story"]]["ids"]))
                        specs.append(make(sp, st, q, "blind"))
                        specs.append(make(sp, st, q, "wrong_story", lang="en", body=info[sp, "en"][wrong["story"]]["ids"], wrong=wrong["story"]))
                        if sp == "val":
                            d = info[sp, "en"][st["story"]]; e = C.sentence_ends(st, d["off"])
                            for kind, sd in KINDS:
                                specs.append(make(sp, st, q, "block_" + kind, lang="en", k=4, seed=sd, body=d["ids"], allow=C.pick(kind, 4, len(d["ids"]), e, d["surp"], sd, st["story"])))
                generate(mx, model, tok, specs, raw, done)
                # Every layer is run on both splits so the auditor can re-check the choice; gates0.py uses only the train-chosen layer.
                for r in sorted(set(GB_LAYERS + GX_LAYERS)):
                    specs = []
                    V = {lg: np.load(tmp / f"{sp}_{lg}_L{r}.npz") for lg in ("en", "es")}
                    for st in S:
                        v = {lg: V[lg][st["story"]] for lg in V}
                        d = info[sp, "en"][st["story"]]; e = C.sentence_ends(st, d["off"]); n = len(d["ids"])
                        for q in st["questions"]:
                            if r in GX_LAYERS:
                                for lg in ("en", "es"):
                                    body = info[sp, lg][st["story"]]["ids"]
                                    specs.append(make(sp, st, q, "own_all", lang=lg, layer=r, body=body, pos=list(range(len(body))), vecs=v[lg]))
                            if r in GB_LAYERS:
                                for k in (4, 6):
                                    for kind, sd in KINDS:
                                        if kind == "true_ends" and k == 6: continue
                                        p = C.pick(kind, k, n, e, d["surp"], sd, st["story"])
                                        specs.append(make(sp, st, q, kind, lang="en", layer=r, k=k, seed=sd, body=d["ids"], pos=p, vecs=v["en"][p]))
                    generate(mx, model, tok, specs, raw, done)
                    print(sp, "layer", r, "done", flush=True)
            C.check_mem(mx, "end", True)
        finally:
            del model, tok; gc.collect(); mx.clear_cache()


if __name__ == "__main__": main()
