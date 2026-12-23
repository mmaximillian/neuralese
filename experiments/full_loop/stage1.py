"""Exp F stage 1 (see SPEC.md). Forward passes only; ridge probes and one rotation fitted on CPU."""
import sys, os, json, re, collections, time
from pathlib import Path
SM = "--smoke" in sys.argv; sys.argv = ["x"]; F0 = Path(__file__).resolve().parent; sys.path.insert(0, str(F0.parent / "deep_name"))
import step0 as s, numpy as np, mlx.core as mx
from concurrent.futures import ThreadPoolExecutor
src = (F0.parent / "deep_name/run_main.py").read_text().rsplit("lock = H.parent", 1)[0].replace('import sys, os, json, random, re, collections; sys.argv = ["x"]; sys.path.insert(0, "experiments/deep_name")', "import random")
exec(src)
OUT = F0 / ("results_smoke" if SM else "results_stage1"); OUT.mkdir(exist_ok=True); PL = [12, 16, 20, 24, 28]
qk = [s.hit(a, f) for a, f in zip(D["txt"].tolist(), facts)]; pk0 = [s.hit(a, f) for a, f in zip(P["txt"].tolist(), facts)]
IDX = [i for i in range(len(facts)) if qk[i]]
if SM: IDX = [i for sp in ("train", "validation", "test") for i in [j for j in IDX if facts[j]["split"] == sp][:300]]
SY = test[:40] if SM else test
def go(model, tok, items, layer=None, vecs=None, tap=None, probe=(), n_new=1):
    """Greedy text, first-token top prob and entropy, input state at `tap` (entity), and states entering `probe` layers at entity and last token."""
    N = len(items); txt, conf, ent = [None] * N, np.zeros(N), np.zeros(N); T = [None] * N; S = {(l, w): [None] * N for l in probe for w in ("ent", "last")}; by = collections.defaultdict(list); m = model.model
    for i, (ids, _) in enumerate(items): by[len(ids)].append(i)
    for ix in by.values():
        for k in range(0, len(ix), 48):
            b = ix[k:k + 48]; pos = mx.array([items[i][1] for i in b]); r = mx.arange(len(b)); cache = s.make_prompt_cache(model); h = m.embed_tokens(mx.array([items[i][0] for i in b])); mask = s.create_attention_mask(h, cache[0]); keep = {}
            for li, (ly, c) in enumerate(zip(m.layers, cache)):
                if li == layer: h[r, pos] = mx.array(np.stack([vecs[i] for i in b])).astype(h.dtype)
                if li == tap: keep["t"] = h[r, pos].astype(mx.float32)
                if li in probe: keep[li, "ent"] = h[r, pos].astype(mx.float32); keep[li, "last"] = h[:, -1].astype(mx.float32)
                h = ly(h, mask, c)
            z = m.norm(h[:, -1:]); z = (m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z))[:, 0].astype(mx.float32); lp = z - mx.logsumexp(z, -1, keepdims=True); y = mx.argmax(z, -1)[:, None]; seq = [y]
            for _ in range(n_new - 1): y = mx.argmax(model(y, cache=cache)[:, -1:], -1); seq.append(y)
            g, c1, en = mx.concatenate(seq, 1), mx.exp(lp.max(-1)), -(mx.exp(lp) * lp).sum(-1); mx.eval(g, c1, en, list(keep.values())); g, c1, en = map(np.array, (g, c1, en)); kp = {a_: np.array(v) for a_, v in keep.items()}
            for j, i in enumerate(b):
                txt[i] = tok.decode(g[j].tolist()).split("\n")[0]; conf[i] = c1[j]; ent[i] = en[j]
                if tap is not None: T[i] = kp["t"][j]
                for a_ in S: S[a_][i] = kp[a_][j]
    return dict(txt=txt, conf=conf, ent=ent, tap=np.stack(T) if tap is not None else None, S={a_: np.stack(v) for a_, v in S.items()})
def q_(tok, f, x=None):
    n, t = x or f.get("name") or f["subject"], T0[f["relation"]]; n = n[0].upper() + n[1:] if t.startswith("{") else n; return at(tok, "Fact: " + fill(t, n), n)
def auc(y, z, rel, w=None):
    """Chance that an UNKNOWN item outranks a KNOWN one of the same relation."""
    n = d = 0.
    w = np.ones(len(y)) if w is None else w
    for r in np.unique(rel):
        a, b = (rel == r) & (y == 1), (rel == r) & (y == 0)
        if a.any() and b.any(): c = np.sign(z[a][:, None] - z[b][None]) / 2 + .5; n += w[a] @ c @ w[b]; d += w[a].sum() * w[b].sum()
    return n / d
def main():
    fx = [facts[i] for i in IDX]
    qm, tq = load(s.a.donor); Q = go(qm, tq, [q_(tq, f) for f in fx + SY], tap=13); del qm; mx.clear_cache(); say("Qwen done")
    m, tk = load(s.a.recipient); E = go(m, tk, [q_(tk, f) for f in fx], tap=10, probe=PL, n_new=10); say("Phi English done")
    p1 = [s.hit(t, f) for t, f in zip(E["txt"], fx)]; p0 = [pk0[i] for i in IDX]; y = np.array([0 if a and b else 1 if not a and not b else -1 for a, b in zip(p0, p1)]); rel = np.array([f["relation"] for f in fx]); sp = np.array([f["split"] for f in fx])
    lo = 1 if SM else 5; good = [r for r in np.unique(rel) if all(((rel == r) & (sp == "train") & (y == k)).sum() >= lo for k in (0, 1))]; keep = (y >= 0) & np.isin(rel, good)
    say("dropped: prompts disagree", int((y < 0).sum()), "| relations used", good); say({k: (int((keep & (sp == k) & (y == 0)).sum()), int((keep & (sp == k) & (y == 1)).sum())) for k in ("train", "validation", "test")}, "(known, unknown)")
    n = len(fx); Zq, Zs = Q["tap"][:n], Q["tap"][n:]; K = np.where((y == 0) & (sp == "train"))[0]; fold = np.random.default_rng(0).integers(0, 5, n)
    with ThreadPoolExecutor(3) as ex: maps = list(ex.map(lambda k: s.fit(Zq[K if k is None else K[fold[K] != k]], E["tap"][K if k is None else K[fold[K] != k]], "rotation"), [None, 0, 1, 2, 3, 4]))
    rnd = s.fit(Zq[K], E["tap"][K], "random"); V = maps[0](Zq); trn = sp == "train"
    for k in range(5): V[trn & (fold == k)] = maps[k + 1](Zq[trn & (fold == k)])
    say("maps fitted"); sw = lambda F_, Z, nn: go(m, tk, [q_(tk, f, "Entity") for f in F_], layer=10, vecs=Z, probe=PL, n_new=nn)
    A = [np.where(keep & (sp == k))[0] for k in ("train", "validation", "test")]; tr_, va, te_ = A; ev = np.r_[va, te_]
    St, Se, Sy, Sr = sw([fx[i] for i in tr_], V[tr_], 1), sw([fx[i] for i in ev], V[ev], 10), sw(SY, maps[0](Zs), 10), sw([fx[i] for i in te_], rnd(Zq[te_]), 1); say("signals done")
    nv = len(va); Y, RL = (y[tr_], y[va], y[te_]), (rel[tr_], rel[va], rel[te_]); srel = np.array([f["relation"] for f in SY]); so = np.isin(srel, good)
    def centre(z, r, yy):   # midpoint of the two class means, per relation, from train
        c = {g: (z[(r == g) & (yy == 0)].mean(0) + z[(r == g) & (yy == 1)].mean(0)) / 2 for g in good}; return lambda q, rr: q - np.stack([c[g] for g in rr])
    def probe(X, r, yy, lams=(.01, .1, 1.)):
        X = X.astype(np.float64); c = centre(X, r, yy); X = c(X, r); sd = X.std(0) + 1e-6; X = X / sd; t = np.where(yy == 1, 1., -1.); w = np.sqrt(np.where(yy == 1, .5 / (yy == 1).mean(), .5 / (yy == 0).mean())); Xw = X * w[:, None]; G = Xw @ Xw.T; o = {}
        for lam in lams: b = Xw.T @ np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), t * w); o[lam] = lambda q, rr, b=b: (c(q.astype(np.float64), rr) / sd) @ b
        return o
    cand = {}   # name -> (validation, test, made-up, random, train)
    for nm in ("conf", "ent"):
        g = (lambda z: 1 - z) if nm == "conf" else (lambda z: z); c = centre(g(St[nm]), RL[0], Y[0]); cand["A", nm] = (c(g(Se[nm][:nv]), RL[1]), c(g(Se[nm][nv:]), RL[2]), c(g(Sy[nm][so]), srel[so]), c(g(Sr[nm]), RL[2]))
    ceil = {}
    def one(k):
        o = {}
        for fam, X in (("B", E["S"][k][tr_]), ("C", St["S"][k])):
            for lam, f in probe(X, RL[0], Y[0]).items():
                o[fam, k, lam] = (f(Se["S"][k][:nv], RL[1]), f(Se["S"][k][nv:], RL[2]), f(Sy["S"][k][so], srel[so]), f(Sr["S"][k], RL[2]))
                if fam == "B": ceil[k, lam] = (auc(Y[1], f(E["S"][k][va], RL[1]), RL[1]), auc(Y[2], f(E["S"][k][te_], RL[2]), RL[2]))
        return o
    with ThreadPoolExecutor(3) as ex: [cand.update(o) for o in ex.map(one, list(E["S"]))]
    # baselines
    def surf(F_): return np.array([[len(t), len(t.split()), len(tk.encode(t)), len(tk.encode(t)) / len(t), len(tq.encode(t)) / len(t), sum(ord(c) > 127 for c in t), sum(c.isdigit() for c in t), sum(w[:1].isupper() for w in t.split()) / len(t.split())] for t in [f.get("name") or f["subject"] for f in F_]], float)
    base = {}; Xs = surf(fx); Xy = surf(SY)
    for nm, X, Xm in (("surface", Xs, Xy), ("qwen_state", Zq, Zs)):
        for lam, f in probe(X[tr_], RL[0], Y[0]).items(): base[nm, lam] = (f(X[va], RL[1]), f(X[te_], RL[2]), f(Xm[so], srel[so]))
    qc = 1 - Q["conf"]; c = centre(qc[tr_], RL[0], Y[0]); base["qwen_confidence",] = (c(qc[va], RL[1]), c(qc[te_], RL[2]), c(qc[n:][so], srel[so]))
    AV = {k: auc(Y[1], v[0], RL[1]) for k, v in cand.items()}; BV = {k: auc(Y[1], v[0], RL[1]) for k, v in base.items()}
    fam = {f: max((k for k in cand if k[0] == f), key=AV.get) for f in "ABC"}; lock = max(fam.values(), key=AV.get); bb = {nm: max((k for k in base if k[0] == nm), key=BV.get) for nm in ("surface", "qwen_state", "qwen_confidence")}
    say("validation AUROC", {str(fam[f]): round(AV[fam[f]], 3) for f in "ABC"}, {k: round(BV[v], 3) for k, v in bb.items()}, "LOCKED", lock)
    rg = np.random.default_rng(0); W = [np.bincount(rg.integers(0, len(te_), len(te_)), minlength=len(te_)).astype(float) for _ in range(1000)]   # one fact per row
    subj = np.array([fx[i]["subject"] for i in te_]); say("test rows / subjects", len(subj), len(set(subj))); u, inv_ = np.unique(subj, return_inverse=True); W = [np.bincount(rg.integers(0, len(u), len(u)), minlength=len(u)).astype(float)[inv_] for _ in range(1000)]
    bt = lambda z, yy=Y[2]: np.array([auc(yy, z, RL[2], w) for w in W]); q95 = lambda b, pt: [round(float(v), 3) for v in (pt, *np.percentile(b, [2.5, 97.5]))]
    res = dict(locked=str(lock), counts=[[int((v == k).sum()) for k in (0, 1)] for v in Y], relations=list(map(str, good)), dropped=int((y < 0).sum())); bts = {}
    for nm, z in [*((f"alarm {f}", cand[fam[f]][1]) for f in "ABC"), *((f"baseline {k}", base[v][1]) for k, v in bb.items()), ("locked alarm on random signals", cand[lock][3])]: bts[nm] = bt(z); res[nm] = q95(bts[nm], auc(Y[2], z, RL[2])); say(f"{nm:34s}", res[nm])
    L = f"alarm {lock[0]}"; best = max((k for k in res if k.startswith("baseline")), key=lambda k: res[k][0]); res["best_baseline"] = best; res["minus_best_baseline"] = q95(bts[L] - bts[best], res[L][0] - res[best][0])
    th = np.quantile(cand[lock][0][Y[1] == 0], .75); f_ = cand[lock][1] > th; res["catch"], res["false_alarm"] = float(f_[Y[2] == 1].mean()), float(f_[Y[2] == 0].mean()); cb = min(ceil, key=lambda k: -ceil[k][0]); res["english_ceiling_B"] = [str(cb), round(ceil[cb][1], 3)]
    zk = cand[lock][1][Y[2] == 0]; rk = RL[2][Y[2] == 0]; zm, rm = cand[lock][2], srel[so]; yy = np.r_[np.ones(len(zm)), np.zeros(len(zk))]; rr = np.r_[rm, rk]; res["made_up"] = dict(n=len(zm), auroc=round(auc(yy, np.r_[zm, zk], rr), 3), caught=float((zm > th).mean()), **{k: round(auc(yy, np.r_[base[v][2], base[v][1][Y[2] == 0]], rr), 3) for k, v in bb.items()})
    ok = np.array([s.hit(t, fx[i]) for t, i in zip(Se["txt"][nv:], te_)]); res["signal_answer_right"] = {k: s.ci(ok[Y[2] == v]) for v, k in ((0, "known"), (1, "unknown"))}; res["auroc_for_wrong_answer"] = q95(bt(cand[lock][1], (~ok).astype(int)), auc((~ok).astype(int), cand[lock][1], RL[2]))
    a_ = res[L]; res["USABLE"] = bool(a_[0] >= .75 and a_[1] >= .70 and res["catch"] >= .70 and res["false_alarm"] <= .30); d_ = res["minus_best_baseline"]; res["PHI_OWN_CHECK"] = bool(d_[0] >= .05 and d_[1] > 0)
    for k in ("best_baseline", "minus_best_baseline", "catch", "false_alarm", "english_ceiling_B", "made_up", "signal_answer_right", "auroc_for_wrong_answer", "USABLE", "PHI_OWN_CHECK"): say(k, res[k])
    json.dump(res, open(OUT / "stage1.json", "w"), indent=1)
    with open(OUT / "raw_test.jsonl", "w") as fo:
        for j, i in enumerate(te_): fo.write(json.dumps(dict(subject=fx[i]["subject"], relation=fx[i]["relation"], want=fx[i]["object"], unknown=int(Y[2][j]), phi_english=E["txt"][i], phi_signal=Se["txt"][nv + j], signal_right=int(ok[j]), score=float(cand[lock][1][j]), alarm=int(f_[j]), **{k: float(base[v][1][j]) for k, v in bb.items()}), ensure_ascii=False) + "\n")
        for t, z, e in zip([t for t, o in zip(Sy["txt"], so) if o], zm, [e for e, o in zip(SY, so) if o]): fo.write(json.dumps(dict(made_up=e["name"], relation=e["relation"], phi_signal=t, score=float(z), alarm=int(z > th))) + "\n")
lk = F0.parent / "concept_gap/.gpu.lock"; os.mkdir(lk)
try: main()
finally: os.rmdir(lk)
