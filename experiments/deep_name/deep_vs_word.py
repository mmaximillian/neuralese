"""Deep or word-level? (SPEC amendment 6)"""
import difflib
src = open("experiments/deep_name/followup.py").read().rsplit("lock = H.parent", 1)[0]; exec(compile(src, "followup", "exec"))
ES = {"Germany": "Alemania", "United Kingdom": "Reino Unido", "United States": "Estados Unidos", "Netherlands": "Países Bajos", "South Korea": "Corea del Sur", "Ivory Coast": "Costa de Marfil", "Sweden": "Suecia", "Switzerland": "Suiza", "Norway": "Noruega", "Spain": "España", "Greece": "Grecia", "England": "Inglaterra", "Turkey": "Turquía", "Hungary": "Hungría", "France": "Francia", "Belgium": "Bélgica", "Croatia": "Croacia", "Ireland": "Irlanda", "New Zealand": "Nueva Zelanda", "South Africa": "Sudáfrica", "Denmark": "Dinamarca", "Poland": "Polonia", "Scotland": "Escocia", "Iceland": "Islandia", "Wales": "Gales", "Japan": "Japón", "Egypt": "Egipto"}
strict = {e for e, z in ES.items() if difflib.SequenceMatcher(None, s.norm(e), s.norm(z)).ratio() < .5}
def go():
    L = {k: [t for t in test if t["relation"] == k] for k in REL}; EN = []; rr = random.Random(21)
    while len(EN) < 200:
        k = list(REL)[len(EN) % len(REL)]; a, b = rr.sample(L[k], 2)
        if a["object"] != b["object"]: EN.append((a, b, (len(EN) // len(REL)) % 2 == 0))
    st = lambda f: fill(T3[f["relation"]][1], f["name"]) + f" {f['object']}."; two = lambda x, y, first: " ".join((x, y) if first else (y, x))
    men = [two(st(a), st(b), z) + "\nFact: " + a["name"] for a, b, z in EN]; SP, mes = [], []; r2 = random.Random(31); nm = [t["name"] for t in test if t["relation"] == "country"]
    pool = [strict, set(ES)]
    for i in range(200):
        a, b = r2.sample(nm, 2); va, vb = r2.sample(sorted(pool[i % 2]), 2); mk = lambda n, v: dict(name=n, relation="country", object=v, aliases=[]); SP.append((mk(a, va), mk(b, vb), (i // 2) % 2 == 0)); q_ = lambda n, v: f"El país donde se encuentra {n} es {ES[v]}."; mes.append(two(q_(a, va), q_(b, vb), (i // 2) % 2 == 0) + "\nDato: " + a)
    used = {s.norm(x) for a, b, _ in EN + SP for f in (a, b) for x in [f["object"], *f["aliases"]]}; TR = [facts[i] for i in tr]; un = np.array([not used & {s.norm(x) for x in [f["object"], *f["aliases"]]} for f in TR]); trn = [ctx(f, f["object"]) for f in TR]; say("train facts", len(TR), "| with every used value removed", int(un.sum()), "| strict countries", sorted(strict))
    q, tq = load(s.a.donor); QL, PL = [0, 7, 13], [0, 6, 10]; Q = {k: spans(q, tq, v, QL) for k, v in dict(tr=trn, en=men, es=mes).items()}; del q; mx.clear_cache(); m, tk = load(s.a.recipient); P_ = {k: spans(m, tk, v, PL) for k, v in dict(tr=trn, en=men, es=mes).items()}; say("states ready"); res, raw, hits = {}, [], {}
    def ev(S, Z, y, nm):
        T = place(m, tk, [T0[a["relation"]].split("{subject}")[1] for a, _, _ in S], Z, y); h = np.array([s.hit(t, a) for t, (a, _, _) in zip(T, S)]).astype(int); g = np.array([s.hit(t, b) for t, (_, b, _) in zip(T, S)]).astype(int); hits[nm] = h; raw.extend(dict(arm=nm, name=a["name"], want=a["object"], other=b["object"], got=t) for (a, b, _), t in zip(S, T))
        yr = np.array([a["object"].isdigit() for a, _, _ in S]); st_ = np.array([a["object"] in strict for a, _, _ in S]); parts = dict(all=np.ones(len(S), bool)); parts.update(dict(years=yr, words=~yr) if S is EN else dict(strict=st_, similar=~st_)); res[nm] = {p: dict(asked=s.ci(h[w]), gap=s.ci((h - g)[w]), n=int(w.sum())) for p, w in parts.items()}; say(nm, {p: (v["asked"], "gap", v["gap"]) for p, v in res[nm].items()})
    for fitn, keep in (("all values", np.ones(len(TR), bool)), ("unseen values", un)):
        for x, y, kinds in ((0, 0, ["ridge_scaled"]), (7, 6, ["ridge_scaled"]), (13, 10, ["ridge_scaled", "rotation"])):
            X, Y = [], []
            for (eq, sq), (ep, sp), k in zip(Q["tr"], P_["tr"], keep):
                if k: c = sorted((set(eq) & set(ep)) - {0, eq[0], ep[0]}); X.append(sq[x][[eq.index(z) for z in c]]); Y.append(sp[y][[ep.index(z) for z in c]])
            for kd in kinds:
                f = s.fit(np.concatenate(X), np.concatenate(Y), kd)
                for S, key in ((EN, "en"), (SP, "es")): ev(S, [f(o[1][x][1:]) for o in Q[key]], y, f"{key} | {fitn} | {x}->{y} {kd}")
    for S, key in ((EN, "en"), (SP, "es")): ev(S, [o[1][6][1:] for o in P_[key]], 6, f"{key} | Phi own 6"); 
    sm = np.array([a["object"] in strict for a, _, _ in SP]); res["paired vs 0->0"] = {}
    for n in hits:
        if "0->0" in n or "own" in n: continue
        key, fitn, _ = n.split(" | "); d = hits[n] - hits[f"{key} | {fitn} | 0->0 ridge_scaled"]; res["paired vs 0->0"][n] = s.ci(d if key == "en" else d[sm]); say("minus 0->0" + (" (strict)" if key == "es" else ""), n, res["paired vs 0->0"][n])
    json.dump(res, open(OUT / "deep_vs_word.json", "w"), indent=1); open(OUT / "deep_vs_word_raw.jsonl", "w").write("\n".join(json.dumps(z, ensure_ascii=False) for z in raw) + "\n")
lock = H.parent / "concept_gap/.gpu.lock"; os.mkdir(lock)
try: go()
finally: os.rmdir(lock)
