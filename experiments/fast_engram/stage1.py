"""Stage 1: move Qwen3-4B's rank-1 edit into Phi-4-mini through neutral maps (SPEC section 4). No gradient call on either model.
Run the phases in order, each in its own process so one model is in memory at a time:
  qdev  Qwen: neutral states, dev writes          phin  Phi: neutral states
  fit   maps, CPU only, saved and hashed          pdev  Phi: pick settings on dev, lock them
  qs1   Qwen: s1 writes (first time s1 is opened) ps1   Phi: test once
--smoke uses 12 dev names everywhere and never opens s1."""
import json, sys
import numpy as np, mlx.core as mx
from common import *
from engine import *
from stage0 import neutral, leak_pairs, ask, recall, PHI, QS

SM = "--smoke" in sys.argv
OUT = H / ("results_smoke1" if SM else "results_stage1")
S0 = H / "results_stage0"
QWEN = "Qwen/Qwen3-4B-Instruct-2507"
QL = [9] if SM else [7, 9, 11]                 # Phi layer 8 of 32 is a quarter of the way up; so is Qwen layer 9 of 36
KINDS = ("ridge_scaled", "rotation")
ROUTES = ("mid", "a")                          # key route (a) and (b) in the spec
AL = [2, 4] if SM else [1, 2, 4, 8, 16]
MAXP, HELD = (4000, 400) if SM else (40000, 2000)
CONTROLS = ("unmodified", "random_rotated", "random_value_true_key", "wrong_entity")
P0L = json.load(open(S0 / "locked.json"))["locked"]
PL, LAM, A0 = P0L["layer"], P0L["lam"], P0L["alpha"]
assert P0L["kind"] == "replace"


# ---------- shared ----------
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def all_values(): return list(dict.fromkeys(g for l in open(H / "entities.jsonl") for g in golds(json.loads(l))))
def texts():
    x = neutral(all_values()); return x[:400] if SM else x
def dev_set():
    d, F, don = load_data("dev"); return (d[:12] if SM else d), F, don
def check_frozen():
    """Maps and settings must be saved, and unchanged, before s1 is opened."""
    j = json.load(open(OUT / "maps_sha256.json"))
    for f, h in j.items(): assert fsha(OUT / f) == h, f"{f} changed after it was hashed"
    lk = json.load(open(OUT / "locked.json")); assert lk["maps_sha256"] == j, "settings were picked with other maps"; return lk["locked"]
def test_set():
    check_frozen(); return dev_set() if SM else load_data("s1")
def pairs(tq, tp, X):
    """Token positions (sentence, qwen, phi) where a word ends and both tokenizers end a token. First token skipped."""
    R = []
    for i, x in enumerate(X):
        o = [{b: j for j, (a, b) in enumerate(t(x, return_offsets_mapping=True)["offset_mapping"]) if j > 0 and b > a} for t in (tq, tp)]
        R += [(i, o[0][c], o[1][c]) for c in sorted(set(o[0]) & set(o[1])) if x[c - 1].isalnum() and (c == len(x) or not x[c].isalnum())]
    R = np.array(R); r = np.random.default_rng(1)
    return R if len(R) <= MAXP else R[np.sort(r.permutation(len(R))[:MAXP])]
def states(lm, X, sent, pos, layers, batch=32):
    """States at many positions per sentence; rows follow (sent, pos)."""
    O = {(l, w): np.zeros((len(sent), lm.dff if w == "a" else lm.d), np.float32) for l in layers for w in ("mid", "a", "out")}
    at = collections.defaultdict(list); [at[int(s)].append(k) for k, s in enumerate(sent)]
    use = sorted(at); items = [lm.ids(X[i]) for i in use]
    for b in groups(items, batch):
        rows = [(j, k) for j, x in enumerate(b) for k in at[use[x]]]; r = mx.array([j for j, _ in rows]); ks = [k for _, k in rows]; p = mx.array(np.asarray(pos)[ks]); K = {}
        h = lm.m.model.embed_tokens(mx.array([items[i][0] for i in b])); mask = create_attention_mask(h, None)
        def tap(li, mid, a, out):
            if li in layers: K.update({(li, w): v[r, p].astype(mx.float32) for w, v in (("mid", mid), ("a", a), ("out", out))})
        for li in range(max(layers) + 1): h, _ = lm.block(li, h, mask, None, tap=tap)
        mx.eval(K)
        for k, v in K.items(): O[k][ks] = np.array(v)
    return O
def write(lm, E, don, lays):
    """Stage 0's `replace` recipe without its gradient reference: key a (mean of 6 contexts), mid (each context), value = donor mean - own state."""
    S = lm.capture([lm.ids(fill(c, e["name"]), e["name"]) for e in E for c in WRITE_CTX], lays); n, m = len(E), len(WRITE_CTX)
    d = lm.capture([lm.ids(fill("Fact: {X}", f["subject"]), f["subject"]) for f in don], lays); rel, obj = (np.array([f[k] for f in don]) for k in ("relation", "object")); W = {}
    for l in lays:
        mu = np.stack([d[l, "out"][(rel == e["relation"]) & (obj == e["object"])].mean(0) for e in E])
        W[f"a{l}"] = S[l, "a"].reshape(n, m, -1).mean(1); W[f"mid{l}"] = S[l, "mid"].reshape(n, m, -1); W[f"v{l}"] = mu - S[l, "out"].reshape(n, m, -1)[:, 0]
    return W
def qwen_own(lm, E, W, C, lays):
    """Does Qwen's own edit work in Qwen (Stage 0's lambda and alpha)?"""
    J = ask(lm, E); it = [lm.ids(p, E[i]["name"]) for i, _, p in J]; ix = [i for i, _, _ in J]; rows = []; res = {}
    for arm, l in [("unmodified_qwen", None)] + [(f"qwen_own_L{l}", l) for l in lays]:
        tx, gn, _ = lm.answer(it) if l is None else lm.answer(it, l, A0 * W[f"v{l}"], whiten(C[l], W[f"a{l}"], LAM), ix)
        res[arm] = [round(100 * float(v.mean()), 1) for v in recall(lm, E, J, tx)]; say(arm, res[arm])
        rows += [dict(arm=arm, id=E[i]["id"], name=E[i]["name"], relation=E[i]["relation"], cluster=E[i]["cluster"], query=q, prompt=p, want=E[i]["object"], golds=golds(E[i]), got=t, gain=round(float(g), 4), hit=int(hit(t, golds(E[i])))) for (i, q, p), t, g in zip(J, tx, gn)]
    return res, rows
def jsonl(name, X): (OUT / name).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in X) + "\n")


# ---------- maps ----------
def fit_map(X, Y, kind):
    X, Y = X.astype(np.float64), Y.astype(np.float64); mx_, my = X.mean(0), Y.mean(0); X, Y = X - mx_, Y - my
    if kind == "ridge_scaled": G = X.T @ X; W = np.linalg.solve(G + .1 * np.trace(G) / len(G) * np.eye(len(G)), X.T @ Y)
    else: U, _, Vt = np.linalg.svd((X.T @ Y).astype(np.float32), full_matrices=False); W = (U @ Vt).astype(np.float64)
    W *= np.sqrt((Y ** 2).sum() / ((X @ W) ** 2).sum()); return dict(W=W.astype(np.float32), mx=mx_.astype(np.float32), my=my.astype(np.float32))
def apply(M, x, linear=False): return x @ M["W"] if linear else (x - M["mx"]) @ M["W"] + M["my"]
def load_map(w, l, kind): return dict(np.load(OUT / f"map_{w}_{l}_{kind}.npz"))
def phi_key(lm, W, l, kind, route):
    """Raw Phi key from Qwen states. 'mid' goes through Phi's own frozen norm and MLP input weights."""
    if route == "a": return apply(load_map("a", l, kind), W[f"a{l}"])
    x = W[f"mid{l}"]; ly = lm.layers[PL]; dt = ly.post_attention_layernorm.weight.dtype
    z = mx.array(apply(load_map("mid", l, kind), x).astype(np.float32)).astype(dt); a = lm.inner(ly.mlp, ly.post_attention_layernorm(z)).astype(mx.float32).mean(1); mx.eval(a); return np.array(a)
def phi_C():
    C = np.load(S0 / "phi_C.npz")["C"].astype(np.float64); return C


# ---------- phases ----------
def qdev():
    from mlx_lm.utils import load_tokenizer, snapshot_download
    from pathlib import Path
    OUT.mkdir(exist_ok=True); X = texts(); lm = LM(QWEN); w0 = lm.weight_hash(); tp = load_tokenizer(Path(snapshot_download(PHI, local_files_only=True, allow_patterns=["*.json"])))._tokenizer
    P = pairs(lm.t, tp, X); np.save(OUT / "pairs.npy", P); say("neutral sentences", len(X), "word-end pairs", len(P))
    for (l, w), v in states(lm, X, P[:, 0], P[:, 1], QL).items(): np.save(OUT / f"q_{w}_{l}.npy", v)
    C, _ = lm.second_moment(X, QL); np.savez(OUT / "qwen_C.npz", **{str(l): c.astype(np.float32) for l, c in C.items()})
    E, _, don = dev_set(); W = write(lm, E, don, QL); np.savez(OUT / "q_dev.npz", **W); res, rows = qwen_own(lm, E, W, C, QL); jsonl("qwen_dev_raw.jsonl", rows); assert lm.weight_hash() == w0
    json.dump(res, open(OUT / "qwen_dev.json", "w"), indent=1)
def phin():
    X = texts(); P = np.load(OUT / "pairs.npy"); lm = LM(PHI)
    for (l, w), v in states(lm, X, P[:, 0], P[:, 2], [PL]).items(): np.save(OUT / f"p_{w}.npy", v)
def fit():
    P = np.load(OUT / "pairs.npy"); s = np.unique(P[:, 0]); r = np.random.default_rng(2).permutation(s); k = int(np.ceil(len(s) * HELD / len(P))); te = np.isin(P[:, 0], r[:k]); H_ = {}; q = {}
    for l in QL:
        for w in ("mid", "a", "out"):
            x, y = np.load(OUT / f"q_{w}_{l}.npy"), np.load(OUT / f"p_{w}.npy")
            for kind in KINDS:
                M = fit_map(x[~te], y[~te], kind); f = f"map_{w}_{l}_{kind}.npz"; np.savez(OUT / f, **M); H_[f] = fsha(OUT / f)
                a, b = apply(M, x[te]) - M["my"], y[te] - M["my"]; q[f] = dict(heldout_cosine=float(((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).mean()), heldout_r2=float(1 - ((a - b) ** 2).sum() / (b ** 2).sum())); say(f, q[f])
    json.dump(q, open(OUT / "map_quality.json", "w"), indent=1); json.dump(H_, open(OUT / "maps_sha256.json", "w"), indent=1)
def pdev():
    E, F, don = dev_set(); W = np.load(OUT / "q_dev.npz"); lm = LM(PHI); w0 = lm.weight_hash(); C = phi_C(); J = ask(lm, E); it = [lm.ids(p, E[i]["name"]) for i, _, p in J]; ix = [i for i, _, _ in J]; R = []; K, V = {}, {}
    own = whiten(C, write(lm, E, don, [PL])[f"a{PL}"], LAM)
    for l in QL:
        for kd in KINDS:
            V[l, kd] = apply(load_map("out", l, kd), W[f"v{l}"], linear=True)
            for rt in ROUTES:
                K[l, kd, rt] = whiten(C, phi_key(lm, W, l, kd, rt), LAM); cs = float(((K[l, kd, rt] * own).sum(1) / np.linalg.norm(K[l, kd, rt], axis=1) / np.linalg.norm(own, axis=1)).mean())
                for a in AL: tx, gn, _ = lm.answer(it, PL, a * V[l, kd], K[l, kd, rt], ix); q, p = recall(lm, E, J, tx); R.append(dict(qwen_layer=l, map=kd, route=rt, alpha=a, q0=100 * float(q.mean()), para=100 * float(p.mean()), gain=float(gn.mean()), key_cosine_to_phi=cs))
                say(l, kd, rt, "best on dev", max(R[-len(AL):], key=lambda r: min(r["q0"] / 70, r["para"] / 50)))
    # same selection rule as Stage 0: best min(q0/70, para/50) with dev leak <= 10 and dev collateral <= 3
    fd = [f for f in F if f["split"] == "dev"]; itr = [lm.ids(realq(f), f["subject"]) for f in fd]; b0 = [hit(t, golds(f), True) for t, f in zip(lm.answer(itr)[0], fd)]; rg = np.random.default_rng(3); pick = np.stack([rg.permutation(len(fd))[:20] for _ in E])
    dl = leak_pairs(E, 11); li = [lm.ids(fill(T[E[j]["relation"]]["q0"], E[j]["name"]), E[j]["name"]) for _, j in dl]; lg = lambda tx: 100 * float(np.mean([hit(t, golds(E[i])) for t, (i, _) in zip(tx, dl)])); lk0 = lg(lm.answer(li)[0])
    ed = lambda r: (PL, r["alpha"] * V[r["qwen_layer"], r["map"]], K[r["qwen_layer"], r["map"], r["route"]])
    def coll(r): tx = lm.answer([itr[j] for i in range(len(E)) for j in pick[i]], *ed(r), np.repeat(np.arange(len(E)), 20))[0]; return 100 * float(np.mean([int(b0[j]) - int(hit(t, golds(fd[j]), True)) for t, j in zip(tx, pick.ravel())]))
    R.sort(key=lambda r: -min(r["q0"] / 70, r["para"] / 50)); best = None
    for r in R:
        r["leak"] = lg(lm.answer(li, *ed(r), [i for i, _ in dl])[0]) - lk0
        if r["leak"] <= 10:
            r["collateral"] = coll(r)
            if r["collateral"] <= 3: best = r; break
    if best is None:
        say("no dev setting has leak <= 10 and collateral <= 3; falling back to the collateral rule")
        for r in R:
            if "collateral" not in r: r["collateral"] = coll(r)
            if r["collateral"] <= 3: best = r; break
    best = best or min(R, key=lambda r: r["collateral"]); assert lm.weight_hash() == w0
    json.dump(dict(locked=best, sweep=R, maps_sha256=json.load(open(OUT / "maps_sha256.json"))), open(OUT / "locked.json", "w"), indent=1); say("LOCKED", best)
def qs1():
    E, _, don = test_set(); l = check_frozen()["qwen_layer"]; lm = LM(QWEN); w0 = lm.weight_hash(); C = {l: np.load(OUT / "qwen_C.npz")[str(l)].astype(np.float64)}
    W = write(lm, E, don, [l]); np.savez(OUT / "q_s1.npz", **W); res, rows = qwen_own(lm, E, W, C, [l]); jsonl("qwen_s1_raw.jsonl", rows); assert lm.weight_hash() == w0; json.dump(res, open(OUT / "qwen_s1.json", "w"), indent=1)
def rand_like(D, seed): r = np.random.default_rng(seed).normal(size=D.shape); return (r * np.linalg.norm(D, axis=1, keepdims=True) / np.linalg.norm(r, axis=1, keepdims=True)).astype(np.float32)
def rotation(d, seed): q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)).astype(np.float32)); return q * np.sign(np.diag(r))
def ps1():
    E, F, don = test_set(); b = check_frozen(); l, kd, rt, a = (b[k] for k in ("qwen_layer", "map", "route", "alpha")); W = np.load(OUT / "q_s1.npz"); lm = LM(PHI); w0 = lm.weight_hash(); C = phi_C(); n = len(E)
    kr = phi_key(lm, W, l, kd, rt); K = whiten(C, kr, LAM); D = a * apply(load_map("out", l, kd), W[f"v{l}"], linear=True)          # built from Qwen's states only
    at = {e["id"]: i for i, e in enumerate(E)}; wr = np.array([at.get(e["wrong_id"], (i + 1) % n) for i, e in enumerate(E)]); assert SM or all(e["wrong_id"] in at for e in E)
    own = write(lm, E, don, [PL]); Kp, Dp = whiten(C, own[f"a{PL}"], LAM), A0 * own[f"v{PL}"]          # ceiling: Phi's own edit
    J = ask(lm, E); it = [lm.ids(p, E[i]["name"]) for i, _, p in J]; ix = np.array([i for i, _, _ in J]); told = [fill(T[E[i]["relation"]]["told"], E[i]["name"], E[i]["object"]) + "\n" + p for i, _, p in J]; raw, S, col = [], {}, []
    arms = dict(unmodified=None, transferred=(D, K, ix), random_rotated=(D @ rotation(lm.d, 21), K @ rotation(lm.dff, 22), ix), random_value_true_key=(rand_like(D, 7), K, ix), wrong_entity=(D, K, wr[ix]), true_key_wrong_value=(D[wr], K, ix),
                phi_own=(Dp, Kp, ix), qwen_key_phi_value=(Dp, K, ix), phi_key_qwen_value=(D, Kp, ix), english_explanation="told", transferred_real_weights="dense")
    for arm, x in arms.items():
        ps = told if x == "told" else [p for _, _, p in J]
        if x is None: tx, gn, _ = lm.answer(it)
        elif isinstance(x, str) and x == "told": tx, gn, _ = lm.answer([lm.ids(p, E[i]["name"]) for (i, _, _), p in zip(J, told)])
        elif isinstance(x, str): tx, gn = lm.answer_dense([it[4 * i:4 * i + 4] for i in range(n)], PL, D, K), [0] * len(J)
        else: tx, gn, _ = lm.answer(it, PL, *x)
        S[arm] = recall(lm, E, J, tx); say(arm, [round(100 * float(v.mean()), 1) for v in S[arm]])
        for (i, q, _), p, t, g in zip(J, ps, tx, gn): e, w = E[i], E[wr[i]]; raw.append(dict(arm=arm, id=e["id"], name=e["name"], relation=e["relation"], cluster=e["cluster"], query=q, prompt=p, want=e["object"], golds=golds(e), other_value=w["object"], other_golds=golds(w), got=t, gain=round(float(g), 4), hit=int(hit(t, golds(e))), hit_start=int(hit(t, golds(e), True)), hit_other=int(hit(t, golds(w)))))
    # collateral: every edit x every real test fact
    ft = [f for f in F if f["split"] == "test"]; nf = len(ft); itr = [lm.ids(realq(f), f["subject"]) for f in ft]; b_ = lm.answer(itr)[0]; ok = np.array([hit(t, golds(f), True) for t, f in zip(b_, ft)], int)
    def collat(arm, sets, names, KK=K):
        tx, _, gm = lm.answer(itr * len(sets), PL, D, KK, np.repeat(np.array(sets), nf, 0)); h = np.array([hit(t, golds(f), True) for t, f in zip(tx, ft * len(sets))], int).reshape(len(sets), nf)
        for j, t in enumerate(tx): f = ft[j % nf]; col.append(dict(arm=arm, edit_id=names[j // nf], real_id=f["id"], relation=f["relation"], object=f["object"], prompt=realq(f), golds=golds(f), got_unedited=b_[j % nf], got_edited=t, max_gain=round(float(gm[j]), 4), hit_unedited=int(ok[j % nf]), hit_edited=int(h[j // nf, j % nf])))
        return 100 * (ok[None] - h).mean(1)
    dr = collat("single", [[i] for i in range(n)], [e["id"] for e in E]); cl = np.array([e["cluster"] for e in E]); res = dict(locked=b, unedited_real_right=float(ok.mean()), collateral=dict(mean=boot(dr / 100, cl), p95=float(np.percentile(dr, 95)), worst=float(dr.max()))); say("collateral", res["collateral"])
    # leak to other names
    L = leak_pairs(E, 5); un = {j: raw[4 * j]["got"] for j in range(n)}; tx, gn, _ = lm.answer([it[4 * j] for _, j in L], PL, D, K, [i for i, _ in L]); lk = np.array([[hit(t, golds(E[i])), hit(un[j], golds(E[i]))] for t, (i, j) in zip(tx, L)], int)
    res["leak_to_other_names"] = dict(edited=100 * float(lk[:, 0].mean()), unedited=100 * float(lk[:, 1].mean()), rise=boot(lk[:, 0] - lk[:, 1], [E[i]["cluster"] for i, _ in L]), pairs=len(L)); res["NAME_SPECIFIC"] = bool(res["leak_to_other_names"]["rise"][0] < 10)
    raw += [dict(arm="leak", id=E[i]["id"], asked=E[j]["id"], prompt=J[4 * j][2], golds=golds(E[i]), got=t, got_unedited=un[j], gain=round(float(g), 4), hit=int(h[0]), hit_unedited=int(h[1])) for (i, j), t, g, h in zip(L, tx, gn, lk)]
    # stacking: plain sums (primary) and a joint closed-form key solve (secondary)
    A = C + LAM * np.trace(C) / len(C) * np.eye(len(C)); Z = np.linalg.solve(A, kr.astype(np.float64).T).T; r = np.random.default_rng(5)
    for sz in (5, 20):
        o = r.permutation(n); G = np.array([o[k:k + sz] for k in range(0, n - sz + 1, sz)])
        if not len(G): continue
        g_of = {int(i): k for k, g in enumerate(G) for i in g}; jj = [j for j, x in enumerate(ix) if int(x) in g_of]; m = np.isin(np.arange(n), G.ravel()); Kj = np.zeros_like(K)
        for g in G: Kj[g] = np.linalg.solve(Z[g] @ kr[g].T, Z[g])
        for tag, KK in (("", K), ("_joint", Kj)):
            arm = f"stack{sz}{tag}"; tx, gn, _ = lm.answer([it[j] for j in jj], PL, D, KK, np.stack([G[g_of[int(ix[j])]] for j in jj])); h = np.array([hit(t, golds(E[ix[j]])) for t, j in zip(tx, jj)], int).reshape(-1, 4)
            raw += [dict(arm=arm, id=E[ix[j]]["id"], group=g_of[int(ix[j])], cluster=E[ix[j]]["cluster"], relation=E[ix[j]]["relation"], query=J[j][1], prompt=J[j][2], golds=golds(E[ix[j]]), got=t, gain=round(float(g), 4), hit=int(hit(t, golds(E[ix[j]])))) for t, g, j in zip(tx, gn, jj)]
            res[arm] = dict(q0=100 * float(h[:, 0].mean()), para=100 * float(h[:, 1:].mean()), alone_q0=100 * float(S["transferred"][0][m].mean()), alone_para=100 * float(S["transferred"][1][m].mean()), collateral=float(collat(arm, G, [f"{arm}-g{k}" for k in range(len(G))], KK).mean())); say(arm, res[arm])
    # verdict
    res["arms"] = {k: dict(q0=boot(v[0], cl), para=boot(v[1], cl)) for k, v in S.items()}; res["per_relation"] = {k: {g: round(100 * float(np.mean([x["hit"] for x in raw if x["arm"] == k and x["relation"] == g])), 1) for g in T} for k in S if not SM}
    res["starts_with_score"] = {k: [round(100 * float(np.mean([x["hit_start"] for x in raw if x["arm"] == k and (x["query"] == "q0") == z])), 1) for z in (True, False)] for k in S}; res["follows_other_value"], res["other_value_rate_unmodified"] = (100 * float(np.mean([x["hit_other"] for x in raw if x["arm"] == k])) for k in ("true_key_wrong_value", "unmodified"))
    def margin(k, arm="transferred"):          # best control re-picked inside each draw
        u, iv = np.unique(cl, return_inverse=True); c = np.bincount(iv); X = np.stack([np.bincount(iv, S[x][k].astype(float)) for x in (arm,) + CONTROLS]); w = np.random.default_rng(0).integers(0, len(u), (10000, len(u))); f = X[:, w].sum(2) / c[w].sum(1); pt = X.sum(1) / c.sum()
        return [round(float(v), 1) for v in (100 * (pt[0] - pt[1:].max()), *np.percentile(100 * (f[0] - f[1:].max(0)), [2.5, 97.5]))]
    res["margin_q0"], res["margin_para"] = margin(0), margin(1); res["margin_real_weights"] = [margin(k, "transferred_real_weights") for k in (0, 1)]
    raw_margin = [100 * (S["transferred"][k].mean() - max(S[x][k].mean() for x in CONTROLS)) for k in (0, 1)]
    res["conditions"] = c = {k: bool(v) for k, v in dict(q0=raw_margin[0] >= 30 and res["margin_q0"][1] > 0, para=raw_margin[1] >= 20 and res["margin_para"][1] > 0, collateral=dr.mean() < 5, collateral_p95=np.percentile(dr, 95) < 10).items()}
    res["TRANSFER"] = all(c.values()) and not SM; s = res.get("stack20"); res["STACKS"] = bool(res["TRANSFER"] and s and s["q0"] >= .8 * s["alone_q0"] and s["collateral"] < 5)
    jsonl("raw.jsonl", raw); jsonl("collateral.jsonl", col); assert lm.weight_hash() == w0, "a Phi weight changed"; res["phi_weights_unchanged"] = True; json.dump(res, open(OUT / "verdict.json", "w"), indent=1); say(json.dumps(res, indent=1))


if __name__ == "__main__":
    ph = sys.argv[1]; f = dict(qdev=qdev, phin=phin, fit=fit, pdev=pdev, qs1=qs1, ps1=ps1)[ph]
    if ph == "fit": f()
    else:
        with gpu(): f()
