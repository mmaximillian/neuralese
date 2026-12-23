"""Per-arm accuracy and paired entity bootstraps for Q2/Q3. Usage: analyze_q23.py [alias_field]"""
import json, sys, collections, numpy as np
F = sys.argv[1] if len(sys.argv) > 1 else "alias_match"
R = [json.loads(l) for l in open("results_q23/q23_merged_with_gemma.jsonl")]
ent = {json.loads(l)["name"]: json.loads(l) for l in open("entities.jsonl")}
key = next(k for k in ("name", "entity", "entity_name") if k in R[0])
qk = next(k for k in ("q_masked", "question") if k in R[0])
depth = {(n, q["q_masked"]): q.get("depth") for n, e in ent.items() for q in e["questions"]}
arms = list(dict.fromkeys(r["arm"] for r in R)); rng = np.random.default_rng(0)
def tab(g, sel):
    T = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in R:
        if r["group"] == g and sel(r): T[r[key]][r["arm"]].append(float(bool(r[F])))
    return [{a: np.mean(v[a]) for a in arms} for v in T.values()]
for g in ("phi_unknown", "invented", "both"):
    for nm, sel in (("ALL", lambda r: True), ("STATED", lambda r: r["kind"] == "STATED"), ("INFERRED", lambda r: r["kind"] == "INFERRED"),
                    ("inf:reason", lambda r: depth.get((r[key], r[qk])) == "reason"), ("inf:lookup", lambda r: depth.get((r[key], r[qk])) == "lookup")):
        E = tab(g, sel); M = np.array([[e[a] for a in arms] for e in E]) * 100
        print(f"\n{g} {nm} n_ent={len(E)}  " + "  ".join(f"{a}={m:.0f}" for a, m in zip(arms, M.mean(0))))
        ix = rng.integers(0, len(M), (4000, len(M))); c = {str(a): i for i, a in enumerate(arms)}
        for x, y in (("2","1"),("3","1"),("3","3c"),("4","2"),("4","6"),("4","7"),("5","4")):
            f = lambda p: next(i for a, i in c.items() if a == p or a.startswith(p + "_") or a.startswith("arm" + p + "_") or a == "arm" + p)
            d = M[:, f(x)] - M[:, f(y)]; b = d[ix].mean(1); print(f"   {x}-{y}: {d.mean():+.1f} [{np.percentile(b,2.5):+.1f},{np.percentile(b,97.5):+.1f}]", end="")
print()
