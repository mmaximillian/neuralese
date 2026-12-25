"""Stage 1: Qwen3-4B reads Spanish stories, Phi-4-mini answers in English at layer 8.
Phases, each its own process, one model at a time:
  qwen_val phi_cal fit phi_val choose qwen_test phi_test        (fit and choose are CPU only and take no lock)
Usage: stage1.py <phase> [--smoke]. Test rows cannot be loaded until `choose` has written choice.json."""
import argparse, collections, gc, hashlib, json, math, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, stage0 as S0

QWEN = "Qwen/Qwen3-4B-Instruct-2507"
R, SENDERS, MAPS = 8, (9, 12, 15), ("ridge", "rotation")
LOCKED = ("SPEC.md", "common.py", "stage0.py", "stage1.py", "verdict1.py", "data.jsonl")
CAL = C.HERE.parent / "stranger" / "data"
CAL_SHA = {"en": "2a1a26adc87f220e661700d76fb25a9eb2d52eaea1a9a314b710234a8fd19257", "es": "5a6b1f505a02bde352bce5aa90a77302df03a109ccdc2345ddbfdc5ce4de75a2"}
SUMMARY = ("Read this Spanish story. It has four events. In English, write one very short clause for each of the four events, in order, "
           "saying who did what with which thing or where. Use at most {w} words in total. Output only the clauses.\n\n{es}")


def cal(smoke):
    out = {}
    for lg, f in (("en", "calibration_en.json"), ("es", "calibration_es_5k.json")):
        b = (CAL / f).read_bytes(); assert hashlib.sha256(b).hexdigest() == CAL_SHA[lg]
        out[lg] = json.loads(b)["train_sentences"][:300 if smoke else None]
    assert len(out["en"]) == len(out["es"])
    return out

def rows(split, smoke, out):
    if split == "test": assert (out / "choice.json").exists(), "test is locked until the val choice is written"
    if smoke: d = C.load_rows((), True); return d["train"] if split == "val" else d["val"]
    return C.load_rows((split,), False)[split]

def spans(tok, texts):
    """Per text: ids (with prefix), first content index, content offsets. Empty texts give no tokens."""
    return [C.tokenize_story(tok, t) for t in texts]

def states(mx, model, sp, layers, path, tag, bs=32):
    """Write content-token states entering each layer to float16 .npy files, in text order, plus row offsets."""
    from mlx_lm.models.base import create_attention_mask
    start = np.concatenate([[0], np.cumsum([len(o) for _, _, o in sp])])
    d = model.model.embed_tokens(mx.array([[0]])).shape[-1]
    mm = {l: np.lib.format.open_memmap(path / f"{tag}_L{l}.npy", "w+", np.float16, (int(start[-1]), d)) for l in layers}
    by = collections.defaultdict(list)
    for i, (ids, _, _) in enumerate(sp): by[len(ids)].append(i)
    for idx in by.values():
        for a in range(0, len(idx), bs):
            C.check_time(); b = idx[a:a + bs]
            h = model.model.embed_tokens(mx.array([sp[i][0] for i in b])); mask = create_attention_mask(h, None)
            for li in range(max(layers) + 1):
                if li in mm:
                    x = np.array(h.astype(mx.float32))
                    for j, i in enumerate(b): mm[li][start[i]:start[i + 1]] = x[j, sp[i][1]:]
                h = model.model.layers[li](h, mask, None) if li < max(layers) else h
            mx.eval(h); C.check_mem(mx, tag); mx.clear_cache()
    for m in mm.values():
        m.flush(); assert np.isfinite(m[:: max(1, len(m) // 2000)]).all()
    np.save(path / f"{tag}_start.npy", start)
    print(tag, "tokens", int(start[-1]), flush=True)


def pairs(a, b):
    """Tokens of the same text that end at the same character. (last token wins when several share an end)"""
    e = {v: i for i, (_, v) in enumerate(b)}
    f = {v: i for i, (_, v) in enumerate(a)}
    return [(i, e[v]) for v, i in f.items() if v in e]

def fit(X, Y, kind):
    """X, Y: float arrays of paired rows. Returns W, b so that y ~ x W + b."""
    n, sx, sy, xx, xy, yy = 0, 0, 0, 0, 0, 0.0
    for a in range(0, len(X), 20000):
        x, y = X[a:a + 20000].astype(np.float64), Y[a:a + 20000].astype(np.float64)
        n += len(x); sx = sx + x.sum(0); sy = sy + y.sum(0); xx = xx + x.T @ x; xy = xy + x.T @ y; yy += float((y * y).sum())
    mx_, my = sx / n, sy / n
    G, K, vy = xx - n * np.outer(mx_, mx_), xy - n * np.outer(mx_, my), yy - n * float(my @ my)
    if kind == "ridge":          # Exp D's scaled ridge, alpha 0.1
        W = np.linalg.solve(G + 0.1 * np.trace(G) / len(G) * np.eye(len(G)), K)
        W *= math.sqrt(vy / float(np.einsum("ij,ij->", W, G @ W)))
    else:                        # centred rotation, one least-squares scale
        U, s, Vt = np.linalg.svd(K, full_matrices=False)
        W = (U @ Vt); W *= s.sum() / float(np.einsum("ij,ij->", W, G @ W))
    return W.astype(np.float32), (my - mx_ @ W).astype(np.float32)

def paired(q, p, prs, qs, ps, perm=None):
    """Stack paired rows. q, p are memmaps; prs per sentence; perm pairs Qwen sentence i with Phi sentence perm[i] by order."""
    if perm is None:
        ix = np.array([(qs[i] + a, ps[i] + b) for i, pr in enumerate(prs) for a, b in pr])
    else:
        ix = np.array([(qs[i] + t, ps[j] + t) for i, j in enumerate(perm) for t in range(min(qs[i + 1] - qs[i], ps[j + 1] - ps[j]))])
    return q[ix[:, 0]].astype(np.float32), p[ix[:, 1]].astype(np.float32)

def sent_means(m, st): return np.stack([m[st[i]:st[i + 1]].astype(np.float32).mean(0) for i in range(len(st) - 1)])

def tokenizers():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QWEN), AutoTokenizer.from_pretrained(C.PHI)


def do_fit(st, smoke, choice=None):
    c = cal(smoke); tq, tp = tokenizers()
    L = lambda t: np.load(st / f"{t}.npy", mmap_mode="r")
    qs, ps = L("q_cal_en_start"), L("p_cal_en_start")
    sq, sp = spans(tq, c["en"]), spans(tp, c["en"])
    pr = [pairs(a[2], b[2]) for a, b in zip(sq, sp)]
    n = sum(map(len, pr))
    if choice:
        N = len(pr); rng = np.random.default_rng(7)
        while True:
            perm = rng.permutation(N)
            if not (perm == np.arange(N)).any(): break
        X, Y = paired(L(f"q_cal_en_L{choice['s']}"), L(f"p_cal_en_L{R}"), pr, qs, ps, perm)
        assert len(X) >= n / 2
        W, b = fit(X, Y, choice["map"]); np.savez(st / "map_permuted.npz", W=W, b=b)
        return {"true_pairs": n, "permuted_pairs": len(X)}
    info = {"en_pairs": n, "qwen_en_tokens": int(qs[-1])}
    for name, s, r in [("L0_map", 0, 0)] + [(f"deep_s{s}", s, R) for s in SENDERS]:
        X, Y = paired(L(f"q_cal_en_L{s}"), L(f"p_cal_en_L{r}"), pr, qs, ps)
        for k in MAPS:
            W, b = fit(X, Y, k); np.savez(st / f"map_{name}_{k}.npz", W=W, b=b)
            info[f"{name}_{k}_fit_cos"] = float(np.mean([(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)) for u, v in zip(X[:2000] @ W + b, Y[:2000])]))
        if s == 0: rms = float(np.sqrt((Y ** 2).mean()))
        print(name, "fitted", flush=True)
    qe, pe = L("q_cal_es_start"), L("p_cal_es_start")
    pr = [pairs(a[2], b[2]) for a, b in zip(spans(tq, c["es"]), spans(tp, c["es"]))]
    X, Y = paired(L("q_cal_es_L0"), L("p_cal_es_L0"), pr, qe, pe); info["es_pairs"] = len(X)
    Xs, Ys = sent_means(L("q_cal_es_L0"), qe), sent_means(L("p_cal_en_L0"), ps)
    for k in MAPS:
        W, b = fit(X, Y, k); np.savez(st / f"map_L0_es_fit_{k}.npz", W=W, b=b)
        W, b = fit(Xs, Ys, k); np.savez(st / f"map_L0_sentmean_{k}.npz", W=W, b=b, rms=rms)   # outputs rescaled to token size
    return info


def spec(q, st, split, arm, enc, pre, body=None, vecs=None, layer=None, **m):
    suf = enc(C.SUFFIX["A"].format(q=q["question"]))
    meta = {"id": q["id"], "story": st["story"], "split": split, "arm": arm, "layer": layer, **m}
    meta["key"] = "|".join(str(meta.get(x)) for x in ("id", "arm", "s", "map"))
    if arm == "blind": return {"q": q, "meta": meta, "ids": enc(C.BLIND) + suf}
    n = len(body) if vecs is None else len(vecs)
    s = {"q": q, "meta": {**meta, "n_payload": n}, "ids": pre + (body if vecs is None else [C.GAP_ID] * n) + suf, "p0": len(pre), "n": n}
    if vecs is not None: s.update(layer=layer, pos=list(range(n)), vecs=vecs)
    return s

def mapped(v, path):
    m = np.load(path); y = v.astype(np.float32) @ m["W"] + m["b"]
    return y * (m["rms"] / np.sqrt((y ** 2).mean(1, keepdims=True))) if "rms" in m else y

def story_states(st, tag, S):
    a, s = np.load(st / f"{tag}.npy", mmap_mode="r"), np.load(st / f"{tag.rsplit('_', 1)[0]}_start.npy")
    return {r["story"]: a[s[i]:s[i + 1]] for i, r in enumerate(S)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    out = C.HERE / ("out1_smoke" if a.smoke else "out1"); st = out / "states"; st.mkdir(parents=True, exist_ok=True)
    h = {n: hashlib.sha256((C.HERE / n).read_bytes()).hexdigest() for n in LOCKED}
    if not a.smoke: assert json.loads((C.HERE / "LOCK_stage1.json").read_text()) == h, "LOCK_stage1.json does not match"
    mark = out / f"done_{a.phase}.json"
    if mark.exists(): assert json.loads(mark.read_text())["code"] == h, "different code"; print(a.phase, "already done"); return
    info = {}
    if a.phase == "fit": info = do_fit(st, a.smoke)
    elif a.phase == "choose":
        d = collections.defaultdict(list)
        for r in map(json.loads, open(out / "raw_val.jsonl")): d[r["arm"], r["s"], r["map"]].append(r["correct"])
        m = {k: float(np.mean(v)) for k, v in d.items()}
        top = lambda arm: max((k for k in m if k[0] == arm), key=lambda k: (m[k], -k[1], k[2] == "ridge"))   # ties: earlier layer, ridge
        _, s, k = top("deep_en_fit")
        ch = {"s": s, "map": k, "r": R, **{x: top(x)[2] for x in ("L0_map", "L0_es_fit", "L0_sentmean")}, "val": {"|".join(map(str, k)): v for k, v in m.items()}}
        ch["permuted"] = do_fit(st, a.smoke, ch)
        used = [f"map_deep_s{s}_{k}", "map_permuted"] + [f"map_{x}_{ch[x]}" for x in ("L0_map", "L0_es_fit", "L0_sentmean")]
        ch["map_sha256"] = {u: hashlib.sha256((st / f"{u}.npz").read_bytes()).hexdigest() for u in used}
        (out / "choice.json").write_text(json.dumps(ch, indent=1)); print(json.dumps(ch, indent=1))
    else:
        split = "test" if a.phase.endswith("test") else "val"
        S = rows(split, a.smoke, out)
        if a.phase == "phi_test":
            ch = json.loads((out / "choice.json").read_text())
            for u, x in ch["map_sha256"].items(): assert hashlib.sha256((st / f"{u}.npz").read_bytes()).hexdigest() == x, u
        with C.gpu_lock():
            import mlx.core as mx
            from mlx_lm import load, generate as gen
            mx.set_memory_limit(C.MEM_LIMIT); mx.set_cache_limit(C.CACHE_LIMIT)
            model = tok = None
            try:
                model, tw = load(QWEN if a.phase.startswith("qwen") else C.PHI); tok = tw._tokenizer
                enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
                if a.phase == "qwen_val":
                    c = cal(a.smoke)
                    states(mx, model, spans(tok, c["en"]), (0,) + SENDERS, st, "q_cal_en"); states(mx, model, spans(tok, c["es"]), (0,), st, "q_cal_es")
                if a.phase.startswith("qwen"):
                    for lg in ("es", "en"): states(mx, model, spans(tok, [r[lg] for r in S]), (0,) + SENDERS, st, f"q_{split}_{lg}")
                if a.phase == "qwen_test":
                    tp = tokenizers()[1]; sm = {}
                    for r in S:
                        C.check_time()
                        B = int(0.30 * len(C.tokenize_story(tp, r["en"])[2]))
                        p = tok.apply_chat_template([{"role": "user", "content": SUMMARY.format(w=int(B * .75), es=r["es"])}], add_generation_prompt=True, tokenize=False)
                        t = " ".join(gen(model, tw, prompt=enc(p), max_tokens=80, verbose=False).split())
                        ids = tp(" " + t, add_special_tokens=False)["input_ids"][:B]
                        cut = tp.decode(ids); w = set(C.re.findall(r"[a-z]+", C.norm(cut)))
                        sm[r["story"]] = {"full": t, "sent": cut, "ids": ids, "budget": B, "answers_kept": sum(C._has(w, q["golds"]) for q in r["questions"])}
                        C.check_mem(mx, "summary"); mx.clear_cache()
                    (out / "summaries.json").write_text(json.dumps(sm, indent=1, ensure_ascii=False))
                if a.phase == "phi_cal":
                    c = cal(a.smoke)
                    states(mx, model, spans(tok, c["en"]), (0, R), st, "p_cal_en"); states(mx, model, spans(tok, c["es"]), (0,), st, "p_cal_es")
                if a.phase in ("phi_val", "phi_test"):
                    pre = enc(C.PRE); raw = out / f"raw_{split}.jsonl"
                    done = {json.loads(l)["key"] for l in open(raw)} if raw.exists() else set()
                    def go(arm, key, layer, map_name=None, src=None, wrong=False, **m):
                        """One arm at a time, so only one set of mapped states is in memory."""
                        V = story_states(st, key, S) if key else None; sp = []
                        for i, r in enumerate(S):
                            t = C.wrong_story(S, i, strict=not a.smoke) if wrong else r
                            v = None if V is None else mapped(V[t["story"]], st / f"{map_name}.npz") if map_name else V[t["story"]]
                            for q in r["questions"]:
                                sp.append(spec(q, r, split, arm, enc, pre, None if src is None else src(r), v, layer, wrong_story_id=t["story"] if wrong else None, **{"s": None, "map": None, **m}))
                        S0.generate(mx, model, tok, sp, raw, done); print(arm, m, "done", flush=True)
                    if split == "val":
                        for k in MAPS:
                            for s in SENDERS: go("deep_en_fit", f"q_val_es_L{s}", R, f"map_deep_s{s}_{k}", s=s, map=k)
                            for x in ("L0_map", "L0_es_fit", "L0_sentmean"): go(x, "q_val_es_L0", 0, f"map_{x}_{k}", s=0, map=k)
                    else:
                        states(mx, model, spans(tok, [r["es"] for r in S]), (R,), st, "p_test_es")
                        s, k = ch["s"], ch["map"]; q8, best = f"q_test_es_L{s}", f"map_deep_s{s}_{k}"
                        sm = json.loads((out / "summaries.json").read_text())
                        go("deep_en_fit", q8, R, best, s=s, map=k)
                        go("wrong_story", q8, R, best, wrong=True, s=s, map=k)
                        go("sentence_permuted", q8, R, "map_permuted", s=s, map=k)
                        for x in ("L0_map", "L0_es_fit", "L0_sentmean"): go(x, "q_test_es_L0", 0, f"map_{x}_{ch[x]}", s=0, map=ch[x])
                        go("deep_english_story", f"q_test_en_L{s}", R, best, s=s, map=k)
                        go("phi_spanish_self", f"p_test_es_L{R}", R)
                        go("blind", None, None)
                        for lg in ("es", "en"): go({"es": "spanish_text", "en": "english_text"}[lg], None, None, src=lambda r: (lambda t: t[0][t[1]:])(C.tokenize_story(tok, r[lg])))
                        go("short_english", None, None, src=lambda r: sm[r["story"]]["ids"])
                C.check_mem(mx, "end", True)
                info = {"peak_gb": mx.get_peak_memory() / 1e9}
            finally:
                del model, tok; gc.collect(); mx.clear_cache()
    mark.write_text(json.dumps({"code": h, "info": info}, indent=1)); print(a.phase, info, flush=True)


if __name__ == "__main__": main()
