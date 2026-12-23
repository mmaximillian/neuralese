"""Positive control for part B, and how many deep states a new fact needs (SPEC amendment 4)."""
import re, sys, os, json, collections
src = open("experiments/deep_name/run_main.py").read().split("lock = H.parent")[0]; exec(compile(src, "run_main", "exec"))
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
KS = (1, 2, 4, 8, 16, 99); PAIRS = [(13, 10), (18, 13), (13, 6), (7, 6)]
def spans(model, tok, texts, layers):
    """Per text: token end offsets and all token states entering each layer."""
    enc = [tok._tokenizer(t, return_offsets_mapping=True) for t in texts]; o = [None] * len(texts); by = collections.defaultdict(list)
    for i, e in enumerate(enc): by[len(e["input_ids"])].append(i)
    for idx in by.values():
        for b in (idx[j:j + 32] for j in range(0, len(idx), 32)):
            h = model.model.embed_tokens(mx.array([enc[i]["input_ids"] for i in b])); mask = create_attention_mask(h, None); st = {}
            for li, ly in enumerate(model.model.layers[:max(layers) + 1]):
                if li in layers: st[li] = h.astype(mx.float32)
                h = ly(h, mask, None)
            mx.eval(st); st = {l: np.array(v) for l, v in st.items()}
            for j, i in enumerate(b): o[i] = ([y for _, y in enc[i]["offset_mapping"]], {l: st[l][j] for l in layers})
    return o
def place(model, tok, posts, Z, layer):
    """'Fact:' + one ' Entity' per state + post; states replace the placeholders at `layer`."""
    enc = lambda t: tok._tokenizer(t, add_special_tokens=False)["input_ids"]; pre, en = enc("Fact:"), enc(" Entity"); assert len(en) == 1
    ids = [pre + en * len(z) + enc(p) for z, p in zip(Z, posts)]; o = [None] * len(ids); by = collections.defaultdict(list)
    for i, z in enumerate(Z): by[len(ids[i]), len(z)].append(i)
    for (_, n), idx in by.items():
        for b in (idx[j:j + 32] for j in range(0, len(idx), 32)):
            c = make_prompt_cache(model); h = model.model.embed_tokens(mx.array([ids[i] for i in b])); mask = create_attention_mask(h, c[0])
            for li, ly in enumerate(model.model.layers):
                if li == layer: h[:, len(pre):len(pre) + n] = mx.array(np.stack([Z[i] for i in b])).astype(h.dtype)
                h = ly(h, mask, c[li])
            head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head; y = mx.argmax(head(model.model.norm(h[:, -1:])), -1); q = [y]
            for _ in range(9): y = mx.argmax(model(y, cache=c)[:, -1:], -1); q.append(y)
            g = np.array(mx.concatenate(q, 1))
            for j, i in enumerate(b): o[i] = tok.decode(g[j].tolist()).split("\n")[0]
    return o
def go():
    TS, DV = test[:200], dev[:80]; TR = [facts[i] for i in tr][:900]; RL = random.Random(5).sample([facts[i] for i in te if T0[facts[i]["relation"]].startswith("{")], 200)
    sets = dict(train=[ctx(f, f["object"]) for f in TR], dev=[ctx(f, f["object"]) for f in DV], right=[ctx(f, f["object"]) for f in TS], other=[ctx(f, f["other"]) for f in TS], real=[ctx(f, f["object"]) for f in RL])
    lq, lp = sorted({x for x, _ in PAIRS}), sorted({y for _, y in PAIRS}); q, tq = load(s.a.donor); Q = {k: spans(q, tq, v, lq) for k, v in sets.items()}; del q; mx.clear_cache(); m, tk = load(s.a.recipient); P_ = {k: spans(m, tk, v, lp) for k, v in sets.items()}; say("states ready")
    post = lambda S: [T0[f["relation"]].split("{subject}")[1] for f in S]; res = {}; raw = []
    assert all(T0[k].startswith("{") for k in REL)
    def ev(S, Z, y, nm, gold=None):
        T = place(m, tk, post(S), Z, y); h = np.array([s.hit(t, f) for t, f in zip(T, gold or S)]); res[nm] = s.ci(h); raw.extend(dict(arm=nm, name=f.get("name") or f["subject"], want=f["object"], got=t) for f, t in zip(S, T)); return h, T
    maps = {}
    for x, y in PAIRS:
        X, Y = [], []
        for (eq, sq), (ep, sp) in zip(Q["train"], P_["train"]):
            c = sorted((set(eq) & set(ep)) - {0, eq[0], ep[0]}); X.append(sq[x][[eq.index(z) for z in c]]); Y.append(sp[y][[ep.index(z) for z in c]])
        X, Y = np.concatenate(X), np.concatenate(Y); maps[x, y] = [s.fit(X, Y, k) for k in ("rotation", "ridge_scaled", "random")]
        for n, k in enumerate(("rotation", "ridge_scaled")): h, _ = ev(DV, [maps[x, y][n](o[1][x][1:]) for o in Q["dev"]], y, f"dev {x}->{y} {k}"); say("dev k=all", (x, y), k, res[f"dev {x}->{y} {k}"], "pairs", len(X))
    n = max((n for n in res if n.startswith("dev")), key=lambda n: res[n][0]); x, y = map(int, n.split()[1].split("->")); mp = maps[x, y][n.endswith("scaled")]; say("LOCKED", n)
    # positive control: one state, contextual path, real facts
    nm = s.fit(np.stack([o[1][13][-1] for o in Q["train"]]), np.stack([o[1][10][-1] for o in P_["train"]]), "rotation"); ev(RL, [nm(o[1][13][-1:]) for o in Q["real"]], 10, "control real facts, k=1, Qwen"); ev(RL, [o[1][10][-1:] for o in P_["real"]], 10, "control real facts, k=1, Phi own")
    for k in KS:
        cut = lambda a: a[1:][-k:]                                # never the first token: its state is an outlier
        ev(TS, [cut(o[1][y]) for o in P_["right"]], y, f"k={k} Phi own"); h, _ = ev(TS, [mp(cut(o[1][x])) for o in Q["right"]], y, f"k={k} Qwen"); g, T = ev(TS, [mp(cut(o[1][x])) for o in Q["other"]], y, f"k={k} Qwen, other value"); res[f"k={k} Qwen minus other"] = s.ci(h.astype(int) - g)
        res[f"k={k} other: gives its own value"] = s.ci([s.hit(t, dict(object=f["other"], aliases=f["other_aliases"])) for t, f in zip(T, TS)])
    ev(TS, [maps[x, y][2](o[1][x][1:]) for o in Q["right"]], y, "k=all random map"); res["mean tokens in span (Qwen, Phi)"] = [float(np.mean([len(o[0]) - 1 for o in z["right"]])) for z in (Q, P_)]
    for a, b in res.items(): say(a, b)
    json.dump(dict(locked=n, res=res), open(OUT / "followup.json", "w"), indent=1); open(OUT / "followup_raw.jsonl", "w").write("\n".join(json.dumps(z, ensure_ascii=False) for z in raw) + "\n")
lock = H.parent / "concept_gap/.gpu.lock"; os.mkdir(lock)
try: go()
finally: os.rmdir(lock)
