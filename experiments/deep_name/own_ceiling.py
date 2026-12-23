"""Ceiling for the binding test by depth: Phi's own states (SPEC amendment 7)."""
src = open("experiments/deep_name/followup.py").read().rsplit("lock = H.parent", 1)[0]; exec(compile(src, "followup", "exec"))
def go():
    L = {k: [t for t in test if t["relation"] == k] for k in REL}; EN = []; rr = random.Random(21)
    while len(EN) < 200:
        k = list(REL)[len(EN) % len(REL)]; a, b = rr.sample(L[k], 2)
        if a["object"] != b["object"]: EN.append((a, b, (len(EN) // len(REL)) % 2 == 0))
    st = lambda f: fill(T3[f["relation"]][1], f["name"]) + f" {f['object']}."; msg = [" ".join((st(a), st(b)) if z else (st(b), st(a))) + "\nFact: " + a["name"] for a, b, z in EN]
    m, tk = load(s.a.recipient); LY = [0, 3, 6, 8, 10, 13, 16]; P_ = spans(m, tk, msg, LY); res = {}
    for y in LY:
        T = place(m, tk, [T0[a["relation"]].split("{subject}")[1] for a, _, _ in EN], [o[1][y][1:] for o in P_], y); h, g = (np.array([s.hit(t, e[i]) for t, e in zip(T, EN)]).astype(int) for i in (0, 1)); res[y] = dict(asked=s.ci(h), other=s.ci(g), gap=s.ci(h - g)); say("Phi own, layer", y, res[y])
    json.dump(res, open(OUT / "own_ceiling.json", "w"), indent=1)
lock = H.parent / "concept_gap/.gpu.lock"; os.mkdir(lock)
try: go()
finally: os.rmdir(lock)
