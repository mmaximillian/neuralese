"""pred-opus independent recount from raw JSONLs. Imports none of the Builder's modules. Usage: audit_recount.py out_smoke|out"""
import json, sys, re, math, hashlib, unicodedata
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; O = H/sys.argv[1]
J = lambda p: [json.loads(l) for l in open(O/p)] if (O/p).exists() else []
D = {r["id"]: r for r in map(json.loads, open(H/"data.jsonl"))}
NW = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), map(str, range(13))))
CM = set("can are and may per was all for not but has had its his her him she who how why you our out any one now new old see say get got let put end men man air sea war art ion age this that with from they them then than have been were will would there their which what when where".split())
def W(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()
    return [NW.get(w, w) for w in re.findall(r"\w+", s) if w not in {"a", "an", "the"}]
inside = lambda g, a: any(a[i:i+len(g)] == g for i in range(len(a)-len(g)+1))
def grade(ans, gold):
    a, g = W(ans), W(gold)
    if not a or not g: return 0
    if len(g) == 1 and not g[0].isdigit() and (len(g[0]) <= 2 or g[0] in CM): return int(a == g)
    if inside(g, a): return 1
    ov = sum((Counter(a) & Counter(g)).values()); return int(2*ov/(len(a)+len(g)) >= .6 and all(w in a for w in g if any(c.isdigit() for c in w)))
S = {r["id"]: r for sp in ("val", "test") for r in J(f"surprisals_{sp}.jsonl")}
S0 = {r["id"]: r for sp in ("val", "test") for r in J(f"phi_surprisals_{sp}.jsonl")}
files = {f: J(f) for f in ("raw_stage0.jsonl", "raw_stage2_val.jsonl", "raw_stage2_test.jsonl")}
STATE = {"phi_own_L6", "sparse_states_L7_L6", "full_latent_L7_L6"}
bad = Counter(); n = 0
def rebuild(sel, k, r, sd):
    s = S.get(r["id"]) or S0[r["id"]]; N = s["N_phi"]
    if sel == "phi_surprisal": v = s["s_phi"]
    elif sel == "qwen_surprisal":
        v = [0.]*N
        for i, (a, b) in enumerate(s["phi_offsets"]):
            v[i] = round(sum(q*max(0, min(b, d)-max(a, c))/(d-c) for (c, d), q in zip(s["qwen_offsets"], s["s_qwen_raw"]) if d > c), 5) if b > a else 0.
    elif sel == "first_k": return list(range(k))
    elif sel == "random": return sorted(int(x) for x in np.random.default_rng(int.from_bytes(hashlib.sha256(f"{sd}:{r['id']}".encode()).digest()[:8], "little")).choice(N, size=k, replace=False))
    else: return None
    return sorted(sorted(range(N), key=lambda i: (-v[i], i))[:k])
runs = lambda s: sorted(len(x) for x in "".join("1" if i in set(s) else "0" for i in range(max(s)+2)).split("0") if x)
phi_sel = {}
for f, R in files.items():
    seen = set()
    for r in R:
        n += 1; d = D[r["id"]]; key = (r["id"], r["medium"], r["selector"], r["budget"], r["seed"]); bad["dup"] += key in seen; seen.add(key)
        bad["gold/cluster/type"] += r["golds"] != d["golds"] or r["cluster"] != d["cluster"] or r["type"] != d["type"]
        bad["split"] += (d["split"] != "train") if "smoke" in sys.argv[1] else (d["split"] != r["split"])
        bad["regrade"] += grade(r["raw_output"], d["golds"][0]) != r["correct"]
        bad["leak"] += r["medium"] in STATE and r["n_real_passage_ids"] != 0
        if r["selector"] in ("none", "summary"): bad["summary over k"] += r["selector"] == "summary" and r["k"] > math.floor(r["budget"]*r["N_phi"]+1e-9); continue
        s = r["selected_positions"]; bad["k"] += not (len(s) == r["k"] == int(r["budget"]*r["N_phi"]))
        w = rebuild(r["selector"], r["k"], r, r["seed"]); bad["selection "+r["selector"]] += w is not None and w != s
        if r["selector"] == "phi_surprisal": phi_sel[r["id"], r["budget"]] = s
    for r in R:
        if r["selector"] == "random_span": bad["span runs"] += runs(r["selected_positions"]) != runs(phi_sel[r["id"], r["budget"]])
print("rows", n, {f: len(R) for f, R in files.items()}, "| problems:", {k: v for k, v in bad.items() if v} or "none", "| checks:", list(bad))
def arm(R, m, s, b, t=None):
    x = defaultdict(list)
    for r in R:
        if (r["medium"], r["selector"], r["budget"]) == (m, s, b) and t in (None, r["type"]): x[r["id"]].append(grade(r["raw_output"], r["golds"][0]))
    return {i: np.mean(v) for i, v in x.items()}
def ci(d, B=4000):
    ids = sorted(d); c = defaultdict(list)
    for i in ids: c[D[i]["cluster"]].append(d[i])
    s = np.array([sum(v) for v in c.values()]); m = np.array([len(v) for v in c.values()]); I = np.random.default_rng(20261223).integers(0, len(s), (B, len(s)))
    q = s[I].sum(1)/m[I].sum(1); return [float(100*s.sum()/m.sum()), *map(float, 100*np.percentile(q, [2.5, 97.5]))]
f3 = lambda x: f"{x[0]:6.1f} [{x[1]:.1f}, {x[2]:.1f}]"
for f, R in files.items():
    if not R: continue
    print("\n==", f)
    for a in sorted({(r["medium"], r["selector"], r["budget"]) for r in R}):
        x = arm(R, *a); rr = [r for r in R if (r["medium"], r["selector"], r["budget"]) == a]
        print(f"{a[0]:22}{a[1]:16}{a[2]:<5} n={len(x):5} seeds={len(rr)/len(x):.0f} acc {f3(ci(x))}  gold-in-sent {100*np.mean([r['answer_in_selection'] for r in rr]):5.1f}  sep {np.mean([r['separator_tokens'] for r in rr]):.0f}")

# ---- Gates and verdicts, written from SPEC.md sections 5-6 before any real result existed ----
SM = "smoke" in sys.argv[1]; R0, RV, RT = (files[f] for f in ("raw_stage0.jsonl", "raw_stage2_val.jsonl", "raw_stage2_test.jsonl"))
pt = lambda x: 100*float(np.mean(list(x.values())))
def diff(a, b, t=None):
    assert a and a.keys() == b.keys(), ("arms cover different items", len(a), len(b)); return ci({i: a[i]-b[i] for i in a})
def complete(R, sp):
    want = {i for i, d in D.items() if d["split"] == sp}; c = defaultdict(set)
    for r in R: c[r["medium"], r["selector"], r["budget"], r["seed"]].add(r["id"])
    b = [k for k, v in c.items() if v != want]; print(f"complete {sp}: {len(c)} arm-seeds, items wanted {len(want)}, incomplete: {b or 'none'}")
FE, NP, TI = ("anchor", "none", 1.0), ("anchor", "none", 0.0), ("anchor_title_only", "none", 0.0)
if R0:
    print("\n== GATES (val)" + ("  [SMOKE: arithmetic check only, not evidence]" if SM else ""))
    if not SM: complete(R0, "val")
    fe, own, rnd = arm(R0, *FE), arm(R0, "phi_own_L6", "phi_surprisal", .3), arm(R0, "phi_own_L6", "random", .3)
    seeds = Counter(r["seed"] for r in R0 if (r["medium"], r["selector"]) == ("phi_own_L6", "random")); assert len(seeds) == 5, seeds
    a, b = diff(fe, arm(R0, *NP)), diff(fe, arm(R0, *TI)); g1 = a[0] >= 25-1e-9 and b[0] >= 25-1e-9
    c, d = diff(own, fe), diff(own, rnd); g2 = c[0] >= -5-1e-9 and d[0] >= 5-1e-9 and d[1] > 0
    tx = {m: arm(R0, m, "phi_surprisal", .3) for m in ("text_with_gaps", "text_compact")}; ch = max(tx, key=lambda m: (round(pt(tx[m]), 9), m == "text_with_gaps")); e = diff(tx[ch], fe); b7 = e[0] >= -10-1e-9
    print("G1", g1, "| full-none", f3(a), "| full-title", f3(b)); print("G2", g2, "| own-full", f3(c), "| own-random", f3(d)); print("text check", b7, "|", ch, "- full", f3(e))
    print("ACTION:", "STOP_UNINFORMATIVE" if not g1 else "LATENT+TEXT" if g2 else "TEXT ONLY" if b7 else "STOP, V1-V3 NOT TESTED")
if RV:
    if not SM: complete(RV, "val")
    x = arm(RV, "full_latent_L7_L6", "none", 1.0)
    if x: q = diff(x, fe); print("G3", q[0] >= -10-1e-9, "| full latent-full", f3(q))
    eng = {}
    for R in (R0, RV):
        for m, z, bb in {(r["medium"], r["selector"], r["budget"]) for r in R}:
            if m in ("text_with_gaps", "text_compact", "qwen_summary") and bb == .3: eng[m, z] = pt(arm(R, m, z, bb))
    top = max(eng.values()); best = sorted(k for k, v in eng.items() if v > top-1e-9); print("best English arm on val", best, round(top, 2), "of", len(eng), "candidates", "| TIED, check the pick rule" if len(best) > 1 else "")
if RT:
    print("\n== VERDICTS (test)" + ("  [SMOKE: arithmetic check only, not evidence]" if SM else ""))
    if not SM: complete(RT, "test")
    T = lambda m, z, b=.3, t=None: arm(RT, m, z, b, t)
    for name, m in (("V1 LATENT_WORTH_IT", "sparse_states_L7_L6"), ("V2 TEXT_WORTH_IT", ch)):
        A = T(m, "phi_surprisal")
        if not A: print(name, "NOT TESTED"); continue
        z = {"full_english": diff(A, arm(RT, *FE)), **{s: diff(A, T(m, s)) for s in ("random", "random_span", "qwen_surprisal", "first_k", "idf", "entities_nums")}}
        ok = z["full_english"][1] > -5 and all(z[s][1] > 0 for s in ("random", "random_span", "qwen_surprisal")); cheap = all(z[s][1] > 0 for s in ("first_k", "idf", "entities_nums"))
        print(name, m, "PASS" + ("" if cheap else " — surprisal adds nothing over a cheap rule") if ok else "FAIL"); [print(f"   minus {k:16}{f3(v)}") for k, v in z.items()]
    A = T("sparse_states_L7_L6", "phi_surprisal")
    if A and RV:
        for m, z in best: q = diff(A, T(m, z)); print("V3 vs", m, z, f3(q), "LATENT_WINS" if q[1] > 0 else "TEXT_WINS" if q[2] < 0 else "TIE (no difference detected, not equivalence)")
        for m in ("text_with_gaps", "text_compact"):
            if T(m, "phi_surprisal"): print("same positions vs", m, f3(diff(A, T(m, "phi_surprisal"))))
