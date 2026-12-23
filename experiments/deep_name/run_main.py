"""Exp D main run, parts A-D (SPEC amendment 2). Forward passes only."""
import sys, os, json, random, re, collections; sys.argv = ["x"]; sys.path.insert(0, "experiments/deep_name")
import step0 as s, numpy as np, mlx.core as mx
from mlx_lm import load
H = s.H; OUT = H / "results_main"; OUT.mkdir(exist_ok=True); say = s.say
T3 = json.load(open(H / "data/templates.json")); T0 = {k: v[0] for k, v in T3.items()}
ents = [json.loads(l) for l in open(H.parent / "concept_gap/entities.jsonl")]
facts = [json.loads(l) for l in open(H / "data/facts.jsonl")]; ours = {s.norm(re.sub(r"\(.*?\)", "", e["name"])) for e in ents}
facts = [f for f in facts if s.norm(re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]
D, P = (np.load(H / f"cache/{n}_{len(facts)}.npz") for n in ("Qwen3-4B-Instruct-2507", "Phi-4-mini-instruct"))
ok = [s.hit(a, f) and s.hit(b, f) for a, b, f in zip(D["txt"].tolist(), P["txt"].tolist(), facts)]
tr = [i for i, f in enumerate(facts) if ok[i] and f["split"] == "train"]; te = [i for i, f in enumerate(facts) if ok[i] and f["split"] == "test"]
def at(tok, txt, name):
    """Ids and last-token index of the LAST occurrence of name."""
    e = tok._tokenizer(txt, return_offsets_mapping=True); end = txt.rindex(name) + len(name); return e["input_ids"], max(i for i, (x, y) in enumerate(e["offset_mapping"]) if x < end and y > x)
fill = lambda t, x: (lambda z: z[0].upper() + z[1:])(t.replace("{subject}", x))
# made-up names with one real, common value each
REL = {"author": "the novel {}", "director": "the film {}", "country": "{}", "citizenship": "{}", "place of birth": "{}", "birth year": "{}", "founding year": "{}"}
r = random.Random(11); A1, A2 = "Bel Cor Dra Fen Gal Hes Jor Kel Lum Mar Nor Oth Pel Quin Ros Sel Tav Ul Ven Wex Yor Zan".split(), "adin avel eth ick immer olan orin osk udra unna ystra ambe ertol".split()
A3 = "Lantern Harbor Orchard Meridian Hollow Ember Passage Thicket Causeway Almanac".split(); real = {s.norm(f["subject"]) for f in facts}; seen, syn = set(), []
vals = {k: [f for f in facts if f["relation"] == k] for k in REL}; top = {k: [v for v, _ in collections.Counter(f["object"] for f in vals[k]).most_common(40)] for k in REL}; al = {(k, f["object"]): f["aliases"] for k in REL for f in vals[k]}
while len(syn) < 520:
    k = list(REL)[len(syn) % len(REL)]; w = r.choice(A1) + r.choice(A2); n = f"{w} {r.choice(A3)}" if k in ("author", "director", "country", "founding year") else f"{w} {r.choice(A1)}{r.choice(A2)}"
    if n in seen or s.norm(n) in real: continue
    seen.add(n); v, u = r.sample(top[k], 2); syn.append(dict(name=REL[k].format(n), relation=k, object=v, aliases=al[k, v], other=u, other_aliases=al[k, u]))
dev, test = syn[:120], syn[120:]
state = lambda T: lambda f, v: fill(T3[f["relation"]][1], f.get("name") or f["subject"]) + f" {v}.\nFact: " + (f.get("name") or f["subject"])
ctx = state(T3); ask = lambda f, x="Entity": "Fact: " + fill(T0[f["relation"]], x)
expl = lambda e, x: f"{x}\nSubject: {e['name']}"; inv = [e for e in ents if e["group"] == "invented"]; wrong = {e["name"]: inv[(i + 7) % len(inv)]["explanation"] for i, e in enumerate(inv)}
def grab(model, tok, L, who):
    c = H / f"cache/main_{who}.npz"
    if c.exists(): return dict(np.load(c))
    jobs = dict(train=[(ctx(facts[i], facts[i]["object"]), facts[i]["subject"]) for i in tr])
    for nm, S in (("dev", dev), ("test", test)): jobs[nm + "_right"] = [(ctx(f, f["object"]), f["name"]) for f in S]; jobs[nm + "_other"] = [(ctx(f, f["other"]), f["name"]) for f in S]; jobs[nm + "_bare"] = [("Fact: " + f["name"], f["name"]) for f in S]
    jobs["ent_bare"] = [("Subject: " + e["name"], e["name"]) for e in ents]; jobs["inv_right"] = [(expl(e, e["explanation"]), e["name"]) for e in inv]; jobs["inv_wrong"] = [(expl(e, wrong[e["name"]]), e["name"]) for e in inv]; o = {}
    for nm, J in jobs.items():
        st = s.run(model, tok, [at(tok, *j) for j in J], taps=L, n_new=1)[1]
        for l in L: o[f"{nm}/{l}"] = st[l]
    np.savez(c, **o); say(who, "states saved"); return o
FQ, LQ, LP = (.3, .4, .5, .6, .7, .8), None, None
def main():
    q, tq = load(s.a.donor); LQ = sorted({13, *(round(x * len(q.model.layers)) for x in FQ)}); Q = grab(q, tq, LQ, "qwen"); del q; mx.clear_cache()
    m, tk = load(s.a.recipient); LP = sorted({10, *(round(x * len(m.model.layers)) for x in FQ)}); R = grab(m, tk, LP, "phi"); raw = []
    def go(S, layer, Z, x="Entity"): return s.run(m, tk, [at(tk, ask(f, x), x) for f in S], layer=layer, vecs=Z)[0]
    H1 = lambda T, S: np.array([s.hit(t, f) for t, f in zip(T, S)])
    # B: choose layers on dev
    own = {l: H1(go(dev, l, R[f"dev_right/{l}"]), dev).mean() for l in LP}; lp = max(own, key=own.get); say("B dev, Phi own state by layer", {k: round(100 * v, 1) for k, v in own.items()})
    g = {}
    for x in LQ:
        for y in sorted(own, key=own.get, reverse=True)[:3]:
            for k in ("rotation", "ridge_scaled"): g[x, y, k] = H1(go(dev, y, s.fit(Q[f"train/{x}"], R[f"train/{y}"], k)(Q[f"dev_right/{x}"])), dev).mean()
    x, y, k = max(g, key=g.get); say("B dev, top maps", [(z, round(100 * g[z], 1)) for z in sorted(g, key=g.get, reverse=True)[:5]], "LOCKED", (x, y, k), "own layer", lp)
    f = s.fit(Q[f"train/{x}"], R[f"train/{y}"], k); rnd = s.fit(Q[f"train/{x}"], R[f"train/{y}"], "random"); B = {}
    B["none"] = go(test, None, None); B["3_qwen_right"] = go(test, y, f(Q[f"test_right/{x}"])); B["3c_qwen_other"] = go(test, y, f(Q[f"test_other/{x}"])); B["2_qwen_bare"] = go(test, y, f(Q[f"test_bare/{x}"])); B["5_random"] = go(test, y, rnd(Q[f"test_right/{x}"]))
    B["4_phi_right"] = go(test, lp, R[f"test_right/{lp}"]); B["4c_phi_other"] = go(test, lp, R[f"test_other/{lp}"])
    B["6_english"] = s.run(m, tk, [at(tk, fill(T3[t["relation"]][1], t["name"]) + f" {t['object']}.\n" + ask(t, t["name"]), t["name"]) for t in test])[0]
    b = {n: H1(T, test).astype(int) for n, T in B.items()}; res = dict(B={n: s.ci(v) for n, v in b.items()}, B_layers=[x, y, k, lp], dev={str(z): float(v) for z, v in g.items()}, own_dev={str(z): float(v) for z, v in own.items()})
    for u, v in (("3_qwen_right", "3c_qwen_other"), ("3_qwen_right", "2_qwen_bare"), ("4_phi_right", "4c_phi_other")): res["B"][f"{u} minus {v}"] = s.ci(b[u] - b[v])
    oth = [dict(object=t["other"], aliases=t["other_aliases"]) for t in test]; res["B"]["3c gives the OTHER value"] = s.ci(H1(B["3c_qwen_other"], oth)); res["B_by_relation"] = {rl: {n: round(100 * float(np.mean([v[i] for i, t in enumerate(test) if t["relation"] == rl])), 1) for n, v in b.items()} for rl in REL}
    for n, v in res["B"].items(): say("B", n, v)
    say("B by relation", {rl: (v["none"], v["3_qwen_right"], v["4_phi_right"], v["6_english"]) for rl, v in res["B_by_relation"].items()})
    for n, T in B.items(): raw += [dict(part="B", arm=n, name=t["name"], relation=t["relation"], want=t["object"], other=t["other"], got=z) for t, z in zip(test, T)]
    # A and C: our entities and questions
    fb = s.fit(D["L13"][tr], P["L10"][tr], "rotation"); rb = s.fit(D["L13"][tr], P["L10"][tr], "random"); pr = lambda q_, n="Entity", c="": (f"{c}Subject: {n}\nQuestion: {q_}\nAnswer:", n)
    def quiz(E, layer=None, Z=None, mode=None):
        J = [(i, e, q_) for i, e in enumerate(E) for q_ in e["questions"]]; it = []
        for i, e, q_ in J:
            txt, n = pr(q_["q_masked"], *((e["name"], e["explanation"] + "\n" if mode == "expl" else "") if mode else ())); head = txt.index("\nQuestion:"); en = tk._tokenizer(txt, return_offsets_mapping=True); it.append((en["input_ids"], max(j for j, (u, v) in enumerate(en["offset_mapping"]) if u < head and v > u and v <= head)))
        T = s.run(m, tk, it, layer=layer, vecs=None if Z is None else [Z[i] for i, _, _ in J], n_new=14)[0]; return J, T
    def score(J, T, arm, part):
        per = collections.defaultdict(list); a = lambda t, g: any(s.norm(z) and f" {s.norm(z)} " in f" {s.norm(t)} " for z in [g["gold"], *g["aliases"]])
        for (_, e, g_), t in zip(J, T): h = a(t, g_); per[e["group"], e["name"]].append(h); raw.append(dict(part=part, arm=arm, name=e["name"], group=e["group"], kind=g_["kind"], q=g_["q_masked"], want=g_["gold"], aliases=g_["aliases"], got=t, alias_match=int(h)))
        return {k_: np.mean(v) for k_, v in per.items()}
    def table(arms, part, prs):
        S = {n: score(*v, n, part) for n, v in arms.items()}; res[part] = {}
        for gp in ("both", "phi_unknown", "invented"):
            K = [k_ for k_ in S[next(iter(S))] if k_[0] == gp]
            if K: res[part][gp] = {**{n: s.ci([v[k_] for k_ in K]) for n, v in S.items()}, **{f"{u} minus {v}": s.ci([S[u][k_] - S[v][k_] for k_ in K]) for u, v in prs}}; say(part, gp, len(K), res[part][gp])
    zb = Q["ent_bare/13"]
    table({"0_none": quiz(ents), "1_name_english": quiz(ents, mode="name"), "2_deep_name": quiz(ents, 10, fb(zb)), "2s_phi_own_bare": quiz(ents, 10, R["ent_bare/10"]), "5_random": quiz(ents, 10, rb(zb)), "6_explanation_english": quiz(ents, mode="expl")}, "A", [("2_deep_name", "0_none"), ("2_deep_name", "1_name_english"), ("2_deep_name", "5_random")])
    table({"3_qwen_right": quiz(inv, y, f(Q[f"inv_right/{x}"])), "3c_qwen_wrong": quiz(inv, y, f(Q[f"inv_wrong/{x}"])), "4_phi_right": quiz(inv, lp, R[f"inv_right/{lp}"]), "4c_phi_wrong": quiz(inv, lp, R[f"inv_wrong/{lp}"])}, "C", [("3_qwen_right", "3c_qwen_wrong"), ("4_phi_right", "4c_phi_wrong")])
    # D: held-out placeholder number
    V = s.pairs(te, facts, 400, 2); d = [p[0] for p in V]; F = [facts[p] for p in d]; res["D"] = {}
    for n, Z in (("map", fb(D["L13"][d])), ("self", P["L10"][d]), ("random", rb(D["L13"][d]))): T = go(F, 10, Z); res["D"][n] = s.ci(H1(T, F)); raw += [dict(part="D", arm=n, name=t["subject"], want=t["object"], got=z) for t, z in zip(F, T)]
    say("D", res["D"]); json.dump(res, open(OUT / "main.json", "w"), indent=1); open(OUT / "raw.jsonl", "w").write("\n".join(json.dumps(z, ensure_ascii=False) for z in raw) + "\n")
lock = H.parent / "concept_gap/.gpu.lock"; os.mkdir(lock)
try: main()
finally: os.rmdir(lock)
