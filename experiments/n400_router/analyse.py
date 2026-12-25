"""Scores and verdicts from raw logs and saved states (CPU only).
  python analyse.py phi|qwen [--smoke]"""
import json, re, sys, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from common import H, LAMBDAS as LAM, REFUSE, load_data, norm, ridge

WHO = sys.argv[1]; SMOKE = "--smoke" in sys.argv; OUT = H / next((a[6:] for a in sys.argv if a.startswith("--out=")), "out_smoke" if SMOKE else "out"); B = 200 if SMOKE else 4000
R = [json.loads(l) for l in open(OUT / f"raw_{WHO}.jsonl")]; D = {d["id"]: d for d in load_data(SMOKE)}
S = np.load(OUT / f"states_{WHO}.npz"); assert list(S["ids"]) == [r["id"] for r in R]
N = len(R); y = np.array([r["y"] for r in R]); reg = np.array([r["regime"] for r in R]); sp = np.array([r["split"] for r in R]); cl = np.array([r["cluster"] for r in R])
kd = np.array([r["kind"] for r in R])
cl = np.array([("asked:" + D[r["id"]]["asked"]) if D[r["id"]].get("asked") else r["cluster"] for r in R])    # C's premise questions are resampled by the person named
def make_auc(y, s):
    """Weighted AUROC with ties counted half; the sort is done once."""
    u, iv = np.unique(np.asarray(s, float), return_inverse=True); n = len(u); a, b = y == 1, y == 0
    def f(w):
        P, N_ = np.bincount(iv, w * a, n), np.bincount(iv, w * b, n); d = P.sum() * N_.sum(); return (P * (np.cumsum(N_) - N_ / 2)).sum() / d if d else np.nan
    return f
auroc = lambda y, s: make_auc(y, s)(np.ones(len(y)))
AB = np.isin(reg, ["A", "B"]); tr, va = AB & (sp == "train"), AB & (sp == "val"); te = sp == "test"
col = lambda k, miss=np.nan: np.array([miss if r.get(k) is None else r[k] for r in R], float)
vauc = lambda s: float(np.mean([auroc(y[va & (reg == g)], s[va & (reg == g)]) for g in "AB"]))

def best(cands):
    """cands: {name: feature matrix}. Fits on A+B train; returns the val winner and all val AUROCs."""
    def one(kv):
        o = {}
        for lam in LAM: s = ridge(kv[1][tr], y[tr], lam)(kv[1]); o[f"{kv[0]}|{lam}"] = (vauc(s), s)
        return o
    al = {}
    with ThreadPoolExecutor(4) as ex: [al.update(o) for o in ex.map(one, cands.items())]
    k = max(al, key=lambda k: al[k][0]); return k, al[k][1], {k: v[0] for k, v in al.items()}

names = [k for k in S.files if k not in ("ids", "L0_last")]; X = {k: S[k].astype(np.float32) for k in names}
W0 = ("who", "what", "when", "where", "which", "why", "how", "in")
def lens(r):
    q = r["question"]; w = norm(q); return [len(w), len(q), r["n_tokens"], len(r["answer"]), sum(c.isdigit() for c in q), sum(c.isupper() for c in q), *[float(x in w[:3]) for x in W0], float(any(c.isdigit() for c in r["answer"]))]
Ls = np.array([lens(r) for r in R], float); hashed = np.zeros((N, 4096), np.float32)
for i, r in enumerate(R):
    w = norm(r["question"]); s = " " + " ".join(w) + " "
    for f in [*w, *(" ".join(p) for p in zip(w, w[1:])), *("#" + s[j:j + 4] for j in range(len(s) - 3))]: hashed[i, zlib.crc32(f.encode()) % 4096] = 1
cn = col("conf_num"); cn = np.where(np.isnan(cn), np.nanmedian(cn[tr]), cn)
raw = dict(first_prob=1 - col("first_prob"), seq_ent=col("seq_ent"), mean_lp=-col("mean_lp"), min_lp=-col("min_lp"), conf_num=-cn, p_yes=-col("p_yes"))
scal = np.column_stack([np.log(np.clip(1 - np.array(col("first_prob")), 1e-6, 1)), raw["first_prob"], raw["seq_ent"], raw["mean_lp"], raw["min_lp"], col("first_ent"), raw["conf_num"], raw["p_yes"], np.log(np.clip(col("p_yes"), 1e-6, 1))])
sig, pick, vals = dict(raw), {}, {}
for nm, c in (("surface", {"len": Ls, "len+ngrams": np.hstack([Ls, hashed])}), ("stack", {"scalars": scal, "scalars+len": np.hstack([scal, Ls])}),
              ("word_embed", {**{k: X[k] for k in names if k.startswith("L0_")}, "L0_qmean+amean": np.hstack([X["L0_qmean"], X["L0_amean"]])}), ("probe", {k: X[k] for k in names if not k.startswith("L0_")})):
    pick[nm], sig[nm], vals[nm] = best(c)
pre = {k: v for k, v in vals["probe"].items() if "_ans" not in k and "_amean" not in k}; k = max(pre, key=pre.get); pick["probe_before_answer"] = k; f, lam = k.split("|"); sig["probe_before_answer"] = ridge(X[f][tr], y[tr], float(lam))(X[f])
CONF = list(raw); BASE = CONF + ["surface", "stack", "word_embed"]; PLAN = CONF + ["surface"]
conf_pick = max(CONF, key=lambda k: vauc(sig[k])); print("picked on val:", pick, "| confidence for routing:", conf_pick)
if "agree" in R[np.where(te)[0][0]]: sig["agree5_diagnostic"] = -col("agree", 0)

def boot(fn, mask):
    """fn(weights over all rows) -> vector. Resamples whole clusters inside each regime."""
    r = np.random.default_rng(0); parts = []
    for g in np.unique(reg[mask]):
        i = np.where(mask & (reg == g))[0]; u, iv = np.unique(cl[i], return_inverse=True); parts.append((i, len(u), iv))
    pt = np.atleast_1d(fn(mask.astype(float))); out = np.empty((B, len(pt)))
    for b in range(B):
        w = np.zeros(N)
        for i, n, iv in parts: w[i] = np.bincount(r.integers(0, n, n), minlength=n)[iv]
        out[b] = fn(w)
    return pt, np.nanpercentile(out, [2.5, 97.5], axis=0)
tri = lambda p, c, j: [float(p[j]), float(c[0][j]), float(c[1][j])]
res = dict(model=WHO, picked=pick, routing_confidence=conf_pick, val_auroc={k: vauc(sig[k]) for k in sig if "agree" not in k}, wrong_rate={g + "_" + s: float(y[(reg == g) & (sp == s)].mean()) for g in "ABC" for s in ("train", "val", "dev", "test") if ((reg == g) & (sp == s)).any()})
order = list(sig)
locked = max(BASE, key=lambda k: vauc(sig[k])); res["baseline_locked_on_val"] = locked
res["penalty_at_grid_edge"] = {k: float(v.split("|")[1]) in (LAM[0], LAM[-1]) for k, v in pick.items()}
def table(gs, kinds=None):
    m = te & np.isin(reg, list(gs)) & (np.isin(kd, kinds) if kinds else True); idx = {g: np.where(m & (reg == g))[0] for g in gs}
    au = {k: [(i, make_auc(y[i], sig[k][i])) for i in idx.values()] for k in order}
    def fn(w):
        a = {k: np.mean([f(w[i]) for i, f in au[k]]) for k in order}; p = a["probe"]
        return np.array([a[k] for k in order] + [p - a[k] for k in order] + [p - max(a[k] for k in BASE), p - max(a[k] for k in PLAN)])
    pt, ci = boot(fn, m); n = len(order)
    return dict(n=int(m.sum()), wrong=int(y[m].sum()), auroc={k: tri(pt, ci, j) for j, k in enumerate(order)}, probe_minus={k: tri(pt, ci, n + j) for j, k in enumerate(order) if k != "probe"}, minus_best=tri(pt, ci, 2 * n), minus_best_plan=tri(pt, ci, 2 * n + 1))
SUB = {"test_A": ("A", None), "test_B": ("B", None), "B_bridge": ("B", ["bridge"]), "B_comparison": ("B", ["comparison"])}
res["in_domain"] = table("AB"); has_c = (te & (reg == "C")).any()
if has_c: SUB.update({"ood_C": ("C", None), "C_answerable": ("C", ["true_premise", "real_simple"]), "C_premise": ("C", ["true_premise", "false_premise"]), "C_invented": ("C", ["real_simple", "invented"])})
for t, (g, k_) in SUB.items(): res[t] = table(g, k_)
ok = lambda t, k="minus_best": t[k][0] >= .05 and t[k][1] > 0
doms = [res["in_domain"]] + ([res["ood_C"]] if has_c else [])
res["V1_plan_baselines_only"] = bool(all(ok(t, "minus_best_plan") for t in doms))
res["KILL"] = {k: bool(res["in_domain"]["probe_minus"][k][0] < .03) for k in CONF}; ind = res["in_domain"]["minus_best"]
res["V1"] = "KILL" if any(res["KILL"].values()) else "PASS" if all(ok(t) for t in doms) else "FAIL (in-domain only passes)" if ok(doms[0]) else "INCONCLUSIVE" if ind[0] >= .03 else "FAIL"

lf = OUT / "raw_llama.jsonl"
if lf.exists():
    L = {r["id"]: r for r in map(json.loads, open(lf))}; m = te & AB; I = np.where(m)[0]; small = 1. - y[I]
    for arm, key in (("V2_llama", "y"), ("V2b_llama_with_passage", "y_ctx")):
        big = np.array([1. - L[R[i]["id"]][key] for i in I]); full = np.zeros(N)
        def routed(s, f):
            """Expected outcome per row when the top share f goes to the big model; ties at the cut are split at random (exact expectation)."""
            v = s[I]; k = f * len(I); cut = np.sort(v)[::-1][min(int(np.ceil(k)), len(I)) - 1]; above, tie = v > cut, v == cut
            p = above + tie * (k - above.sum()) / tie.sum(); return p * big + (1 - p) * small
        perfect = big - small; keys = [k for k in order if "agree" not in k]; arms = {}
        for f in (.1, .2, .3, .4, .5, .6):
            V = {k: routed(sig[k], f) for k in keys}; V["random"] = (1 - f) * small + f * big; V["perfect"] = routed(np.bincount(I, perfect, N), f); V["never"], V["always"] = small, big
            ks = list(V); M = np.stack([V[k] for k in ks])
            def fn(w): a = M @ w[I] / w[I].sum(); d = dict(zip(ks, a)); return np.array([*a, d["probe"] - d[conf_pick], d["probe"] - d["random"], d["probe"] / d["always"], d["never"] / d["always"], d["always"] - d["never"], d["perfect"] - d["random"], (d["probe"] - d["never"]) / (d["always"] - d["never"])])
            pt, ci = boot(fn, m); arms[str(f)] = {**{k: tri(pt, ci, j) for j, k in enumerate(ks)}, "probe_minus_confidence": tri(pt, ci, len(ks)), "probe_minus_random": tri(pt, ci, len(ks) + 1), "probe_share_of_big": tri(pt, ci, len(ks) + 2), "never_share_of_big": tri(pt, ci, len(ks) + 3), "headroom": tri(pt, ci, len(ks) + 4), "perfect_minus_random": tri(pt, ci, len(ks) + 5), "headroom_captured": tri(pt, ci, len(ks) + 6)}
        c = arms["0.4"]; crit = dict(ge90=c["probe_share_of_big"][0] >= .9, beats_conf=c["probe_minus_confidence"][1] > 0, beats_random=c["probe_minus_random"][1] > 0, headroom=c["never_share_of_big"][0] < .9)
        th = np.quantile(sig["probe"][va], .6); res[arm] = dict(curve=arms, criteria={k: bool(v) for k, v in crit.items()}, verdict="NOT TESTABLE" if not crit["headroom"] else "PASS" if all(crit.values()) else "FAIL", val_threshold=float(th), val_threshold_escalates=float((sig["probe"][I] > th).mean()))
if has_c:
    th = np.quantile(sig["probe"][va], .6); C = te & (reg == "C"); rf = np.array([bool(REFUSE.search(r["answer"].replace("\u2019", "'"))) for r in R])
    res["C_by_kind"] = {k: dict(n=int((C & (kd == k)).sum()), unacceptable=float(y[C & (kd == k)].mean()), refuses=float(rf[C & (kd == k)].mean()), probe_flags=float((sig["probe"][C & (kd == k)] > th).mean())) for k in np.unique(kd[C])}
json.dump(res, open(OUT / f"results_{WHO}.json", "w"), indent=1); json.dump(vals, open(OUT / f"val_candidates_{WHO}.json", "w"), indent=1)
with open(OUT / f"scores_{WHO}.jsonl", "w") as fo:
    for i in np.where(sp != "train")[0]: fo.write(json.dumps(dict(id=R[i]["id"], regime=R[i]["regime"], kind=R[i]["kind"], split=R[i]["split"], cluster=R[i]["cluster"], y=int(y[i]), **{k: float(v[i]) for k, v in sig.items()}), ensure_ascii=False) + "\n")
for t in ("in_domain", *SUB):
    if t in res: print("\n" + t, "probe - best:", np.round(res[t]["minus_best"], 3), "| plan set:", np.round(res[t]["minus_best_plan"], 3)); [print(f"  {k:22s}", np.round(v, 3)) for k, v in res[t]["auroc"].items()]
print({k: res[k] for k in ("wrong_rate", "V1", "baseline_locked_on_val", "penalty_at_grid_edge", "V1_plan_baselines_only", "KILL")}); [print(a, res[a]["verdict"], res[a]["criteria"], {k: np.round(v, 3).tolist() for k, v in res[a]["curve"]["0.4"].items()}) for a in ("V2_llama", "V2b_llama_with_passage") if a in res]; print(res.get("C_by_kind"))
