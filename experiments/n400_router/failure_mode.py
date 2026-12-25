"""SPEC section 8, exploratory, CPU only: invented / false premise / real entity answered wrongly. Train C dev, test C test, Phi.
Layer, position and penalty are picked by 5-fold accuracy on C dev."""
import json, zlib
import numpy as np
from common import H, LAMBDAS, norm, ridge
R = [json.loads(l) for l in open(H / "out/raw_phi.jsonl")]; S = np.load(H / "out/states_phi.npz"); D = {d["id"]: d for d in map(json.loads, open(H / "data.jsonl"))}
lab = {"invented": 0, "false_premise": 1, "true_premise": 2, "real_simple": 2}
ix = [i for i, r in enumerate(R) if r["regime"] == "C" and (lab[r["kind"]] < 2 or r["y"] == 1)]
t = np.array([lab[R[i]["kind"]] for i in ix]); dev = np.array([R[i]["split"] == "dev" for i in ix]); te = ~dev
cl = np.array([D[R[i]["id"]].get("asked") or R[i]["cluster"] for i in ix])
hs = np.zeros((len(ix), 4096), np.float32)
for j, i in enumerate(ix):
    w = norm(R[i]["question"]); s = " " + " ".join(w) + " "
    for f in [*w, *(" ".join(p) for p in zip(w, w[1:])), *("#" + s[k:k + 4] for k in range(len(s) - 3))]: hs[j, zlib.crc32(f.encode()) % 4096] = 1
X = {k: S[k][ix].astype(np.float32) for k in S.files if k not in ("ids", "L0_last")}
fam = {"surface": {"ngrams": hs}, "word_embed": {**{k: v for k, v in X.items() if k.startswith("L0_")}, "L0_q+a": np.hstack([X["L0_qmean"], X["L0_amean"]])}, "probe": {k: v for k, v in X.items() if not k.startswith("L0_")}}
def pred(V, a, lam): return np.stack([ridge(V[a], (t[a] == c).astype(int), lam)(V) for c in range(3)], 1).argmax(1)
bal = lambda p, m, w=None: np.mean([np.average(p[m & (t == c)] == c, weights=None if w is None else w[m & (t == c)]) for c in range(3)])
u, g = np.unique(cl, return_inverse=True); fold = np.random.default_rng(0).integers(0, 5, len(u))[g]; out, P = {}, {}
for nm, C in fam.items():
    sc = {}
    for k, V in C.items():
        for lam in LAMBDAS:
            p = np.full(len(t), -1)
            for f in range(5): v = dev & (fold == f); p[v] = pred(V, dev & (fold != f), lam)[v]
            sc[k, lam] = bal(p, dev)
    b = max(sc, key=sc.get); P[nm] = pred(C[b[0]], dev, b[1]); out[nm] = dict(picked=str(b), test_balanced_accuracy=float(bal(P[nm], te)), recall={n: float((P[nm][te & (t == c)] == c).mean()) for c, n in enumerate(("invented", "false_premise", "real_but_wrong"))})
r = np.random.default_rng(0); ut, gt = np.unique(cl[te], return_inverse=True); df = {k: [] for k in ("surface", "word_embed")}
for _ in range(4000):
    w = np.zeros(len(t)); w[te] = np.bincount(r.integers(0, len(ut), len(ut)), minlength=len(ut))[gt]; a = {k: bal(p, te, w) for k, p in P.items()}
    for k in df: df[k].append(a["probe"] - a[k])
out["probe_minus"] = {k: [float(bal(P["probe"], te) - bal(P[k], te)), *map(float, np.percentile(v, [2.5, 97.5]))] for k, v in df.items()}
out["n_dev"], out["n_test"] = np.bincount(t[dev]).tolist(), np.bincount(t[te]).tolist()
json.dump(out, open(H / "out/failure_mode.json", "w"), indent=1); print(json.dumps(out, indent=1))
# Post-hoc: same template only (book and film year questions), false premise vs true premise answered wrongly
k2 = np.array([R[i]["kind"] for i in ix]); m = te & np.isin(k2, ["false_premise", "true_premise"])
from common import auroc
b = {nm: eval(out[nm]["picked"]) for nm in fam}; z = {}
for nm, (a, lam) in b.items():
    tr = dev & np.isin(k2, ["false_premise", "true_premise"]); V = fam[nm][a]; z[nm] = ridge(V[tr], (t[tr] == 1).astype(int), lam)(V)
uu, gg = np.unique(cl[m], return_inverse=True); bs = {nm: [] for nm in z}
for _ in range(4000):
    w = np.bincount(r.integers(0, len(uu), len(uu)), minlength=len(uu))[gg]
    for nm in z: bs[nm].append(auroc(t[m] == 1, z[nm][m], w))
ph = {nm: [auroc(t[m] == 1, z[nm][m]), *map(float, np.percentile(bs[nm], [2.5, 97.5]))] for nm in z}
for c in ("surface", "word_embed"): d = np.array(bs["probe"]) - np.array(bs[c]); ph["probe_minus_" + c] = [ph["probe"][0] - ph[c][0], *map(float, np.percentile(d, [2.5, 97.5]))]
out["posthoc_same_template_auroc"] = dict(n=int(m.sum()), n_false=int((t[m] == 1).sum()), n_train=int(tr.sum()), **ph)
json.dump(out, open(H / "out/failure_mode.json", "w"), indent=1); print(json.dumps(out["posthoc_same_template_auroc"]))
py = -np.array([R[i]["p_yes"] for i in ix]); r = np.random.default_rng(1); d = []; q = []
for _ in range(4000): w = np.bincount(r.integers(0, len(uu), len(uu)), minlength=len(uu))[gg]; q.append(auroc(t[m] == 1, py[m], w)); d.append(auroc(t[m] == 1, z["probe"][m], w) - q[-1])
a = auroc(t[m] == 1, py[m]); out["posthoc_same_template_auroc"].update(p_yes=[a, *map(float, np.percentile(q, [2.5, 97.5]))], probe_minus_p_yes=[ph["probe"][0] - a, *map(float, np.percentile(d, [2.5, 97.5]))])
json.dump(out, open(H / "out/failure_mode.json", "w"), indent=1); print({k: np.round(out["posthoc_same_template_auroc"][k], 3).tolist() for k in ("p_yes", "probe_minus_p_yes")})
