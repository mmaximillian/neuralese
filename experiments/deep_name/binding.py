"""Is the fact tied to the right name? (SPEC amendment 5)"""
src = open("experiments/deep_name/followup.py").read().rsplit("lock = H.parent", 1)[0]; exec(compile(src, "followup", "exec"))
def go():
    L = {k: [t for t in test if t["relation"] == k] for k in REL}; items = []; rr = random.Random(21)
    while len(items) < 200:
        k = list(REL)[len(items) % len(REL)]; a, b = rr.sample(L[k], 2)
        if a["object"] != b["object"]: items.append((a, b, (len(items) // len(REL)) % 2 == 0))
    st = lambda f: fill(T3[f["relation"]][1], f["name"]) + f" {f['object']}."
    msg = [" ".join((st(a), st(b)) if first else (st(b), st(a))) + "\nFact: " + a["name"] for a, b, first in items]; TR = [facts[i] for i in tr][:900]; trn = [ctx(f, f["object"]) for f in TR]
    q, tq = load(s.a.donor); Qt, Qm = spans(q, tq, trn, [7]), spans(q, tq, msg, [7]); del q; mx.clear_cache(); m, tk = load(s.a.recipient); Pt, Pm = spans(m, tk, trn, [6]), spans(m, tk, msg, [6]); X, Y = [], []
    for (eq, sq), (ep, sp) in zip(Qt, Pt): c = sorted((set(eq) & set(ep)) - {0, eq[0], ep[0]}); X.append(sq[7][[eq.index(z) for z in c]]); Y.append(sp[6][[ep.index(z) for z in c]])
    f = s.fit(np.concatenate(X), np.concatenate(Y), "ridge_scaled"); post = [T0[a["relation"]].split("{subject}")[1] for a, _, _ in items]; fst = np.array([z for *_, z in items]); res, raw = {}, []
    en = [at(tk, t + p, a["name"]) for t, p, (a, _, _) in zip(msg, post, items)]
    for nm, T in (("Qwen mapped", place(m, tk, post, [f(o[1][7][1:]) for o in Qm], 6)), ("Phi own", place(m, tk, post, [o[1][6][1:] for o in Pm], 6)), ("English", s.run(m, tk, en)[0])):
        h = np.array([s.hit(t, a) for t, (a, _, _) in zip(T, items)]).astype(int); g = np.array([s.hit(t, b) for t, (_, b, _) in zip(T, items)]).astype(int)
        res[nm] = dict(asked=s.ci(h), other=s.ci(g), gap=s.ci(h - g), gap_asked_first=s.ci((h - g)[fst]), gap_asked_second=s.ci((h - g)[~fst])); say(nm, res[nm]); raw += [dict(arm=nm, msg=t, want=a["object"], other=b["object"], got=z) for t, (a, b, _), z in zip(msg, items, T)]
    json.dump(res, open(OUT / "binding.json", "w"), indent=1); open(OUT / "binding_raw.jsonl", "w").write("\n".join(json.dumps(z, ensure_ascii=False) for z in raw) + "\n"); [print(z["msg"].replace("\n", " / "), "=>", z["got"]) for z in raw[:8]]
lock = H.parent / "concept_gap/.gpu.lock"; os.mkdir(lock)
try: go()
finally: os.rmdir(lock)
