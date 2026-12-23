"""Exp F v2, the check (SPEC_v2.md). Forward passes, ridge maps and ridge probes only."""
import sys, os, json, re, collections, pickle, random as rnd_
from pathlib import Path
SM = "--smoke" in sys.argv; RE = "--reuse" in sys.argv; sys.argv = ["x"]; F0 = Path(__file__).resolve().parent; sys.path.insert(0, str(F0.parent / "deep_name"))
import step0 as s, numpy as np, mlx.core as mx
from concurrent.futures import ThreadPoolExecutor
exec((F0.parent / "deep_name/run_main.py").read_text().rsplit("lock = H.parent", 1)[0].replace('import sys, os, json, random, re, collections; sys.argv = ["x"]; sys.path.insert(0, "experiments/deep_name")', "import random"))
OUT = F0 / ("results_smoke_v2" if SM else "results_v2"); OUT.mkdir(exist_ok=True); SPL = json.load(open(F0 / "split_v2.json"))
if SM:
    g_ = np.random.default_rng(5); t_ = [int(i) for i in g_.permutation(SPL["train"])[:700]]; su = sorted({facts[i]["subject"] for i in t_}); sh = dict(zip(su, g_.integers(0, 4, len(su)))); part = lambda i: ("train", "train", "validation", "test")[sh[facts[i]["subject"]]]
    MP = [i for i in t_ if part(i) == "train"] + [i for i in SPL["map"] if facts[i]["subject"] not in sh][:2000]
else: t_ = SPL["train"] + SPL["validation"] + SPL["test"]; w_ = {i: k for k in ("train", "validation", "test") for i in SPL[k]}; part = w_.get; MP = SPL["map"]
fx = [facts[i] for i in t_]; sp = np.array([part(i) for i in t_]); rel = np.array([f["relation"] for f in fx]); n = len(fx)
# new made-up names
rr = rnd_.Random(77); old = {f["name"] for f in syn}; MU = []
while len(MU) < (30 if SM else 300):
    k = list(REL)[len(MU) % len(REL)]; w = rr.choice(A1) + rr.choice(A2); nm = f"{w} {rr.choice(A3)}" if k in ("author", "director", "country", "founding year") else f"{w} {rr.choice(A1)}{rr.choice(A2)}"; nm = REL[k].format(nm)
    if nm in old or s.norm(nm) in real: continue
    old.add(nm); v = rr.choice(top[k]); MU.append(dict(name=nm, relation=k, object=v, aliases=al[k, v]))
NM = lambda f: f.get("name") or f["subject"]; neu = lambda f: f"The next line is about {NM(f)}."; told = lambda f: fill(T3[f["relation"]][1], NM(f)) + f" {f['object']}."
ALL = fx + MU + MU; PRE = [neu(f) for f in fx] + [told(f) for f in MU] + [neu(f) for f in MU]; M1, M2 = slice(n, n + len(MU)), slice(n + len(MU), None)
def ques(f):   # question with the name capitalised only when it opens the sentence, as `fill` does
    t, x = T0[f["relation"]], NM(f); x = x[0].upper() + x[1:] if t.startswith("{") else x; return "Fact: " + fill(t, x), x
def states(model, tok, texts, layers, pick):
    """States entering `layers` at the token indices pick[i]."""
    enc = [tok._tokenizer(t)["input_ids"] for t in texts]; o = {l: [None] * len(texts) for l in layers}; by = collections.defaultdict(list); [by[len(e)].append(i) for i, e in enumerate(enc)]
    for ix in by.values():
        for k in range(0, len(ix), 64):
            b = ix[k:k + 64]; h = model.model.embed_tokens(mx.array([enc[i] for i in b])); mask = create_mask(h, None); st = {}
            for li, ly in enumerate(model.model.layers[:max(layers) + 1]):
                if li in layers: st[li] = h.astype(mx.float32)
                if li < max(layers): h = ly(h, mask, None)
            mx.eval(st)
            for l in layers:
                a = np.array(st[l])
                for j, i in enumerate(b): o[l][i] = a[j][pick[i]]
    return o
create_mask = s.create_attention_mask
def off(tok, t): return tok._tokenizer(t, return_offsets_mapping=True)["offset_mapping"]
def nametok(tok, t, x): a = t.rindex(x); return [i for i, (u, v) in enumerate(off(tok, t)) if v > a and u < a + len(x) and v > u]
def go(model, tok, ids, pos, Z=None, layer=None, probe=(), n_new=1):
    """Z[i]: (k, d) states replacing the k tokens that end at pos[i]."""
    N = len(ids); txt, conf, ent = [None] * N, np.zeros(N), np.zeros(N); S = {(l, w): np.zeros((N, model.args.hidden_size), np.float32) for l in probe for w in ("ent", "last")}; by = collections.defaultdict(list); m = model.model
    for i in range(N): by[len(ids[i]), *((pos[i], len(Z[i])) if Z is not None else ())].append(i)
    for key, ix in by.items():
        for k in range(0, len(ix), 48):
            b = ix[k:k + 48]; ps = mx.array([pos[i] for i in b]); r = mx.arange(len(b)); cache = s.make_prompt_cache(model); h = m.embed_tokens(mx.array([ids[i] for i in b])); mask = create_mask(h, cache[0]); keep = {}
            for li, (ly, c) in enumerate(zip(m.layers, cache)):
                if li == layer: p_, q__ = key[1], key[2]; h[:, p_ - q__ + 1:p_ + 1] = mx.array(np.stack([Z[i] for i in b])).astype(h.dtype)
                if li in probe: keep[li, "ent"] = h[r, ps].astype(mx.float32); keep[li, "last"] = h[:, -1].astype(mx.float32)
                h = ly(h, mask, c)
            z = m.norm(h[:, -1:]); z = (m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z))[:, 0].astype(mx.float32); lp = z - mx.logsumexp(z, -1, keepdims=True); y = mx.argmax(z, -1)[:, None]; seq = [y]
            for _ in range(n_new - 1): y = mx.argmax(model(y, cache=cache)[:, -1:], -1); seq.append(y)
            g, c1, en = mx.concatenate(seq, 1), mx.exp(lp.max(-1)), -(mx.exp(lp) * lp).sum(-1); mx.eval(g, c1, en, list(keep.values())); g = np.array(g); conf[b], ent[b] = np.array(c1), np.array(en)
            for a_ in S: S[a_][b] = np.array(keep[a_])
            for j, i in enumerate(b): txt[i] = tok.decode(g[j].tolist()).split("\n")[0]
    return dict(txt=txt, conf=conf, ent=ent, S=S)
def ridge(st):
    """Exp D's ridge_scaled from sums (n, sx, sy, xx, xy, yy)."""
    k, sx, sy, xx, xy, yy = st; mx_, my = sx / k, sy / k; G = xx - k * np.outer(mx_, mx_); C = xy - k * np.outer(mx_, my); W = np.linalg.solve(G + .1 * np.trace(G) / len(G) * np.eye(len(G)), C); W *= np.sqrt((yy - k * my @ my) / np.einsum("ij,ij->", W, G @ W)); return lambda z: ((z - mx_) @ W + my).astype(np.float32)
QL, PL = [14, 18, 22, 27, 31], [12, 16, 20, 24, 28]
def collect():
    qm, tq = load(s.a.donor); _, tk = None, load(s.a.recipient)[1]; fit_t = [neu(facts[i]) + "\nFact: " + fill(T0[facts[i]["relation"]], facts[i]["subject"]) + f" {facts[i]['object']}." for i in MP]; pq, pp = [], []
    for t in fit_t:
        a = t.index("\nFact:") + 6; eq, ep = ({v: j for j, (u, v) in enumerate(off(k, t)) if v > a and v > u} for k in (tq, tk)); c = sorted(set(eq) & set(ep)); pq.append([eq[v] for v in c]); pp.append([ep[v] for v in c])
    say("map texts", len(fit_t), "pairs", sum(map(len, pq))); XQ = states(qm, tq, fit_t, [0, 7], pq); msg = [p + "\nFact: " + NM(f) for p, f in zip(PRE, ALL)]; pk = [nametok(tq, t, NM(f)) for t, f in zip(msg, ALL)]; MS = states(qm, tq, msg, [0, 7, 13], pk)
    qi = [at(tq, p + "\n" + ques(f)[0], ques(f)[1]) for p, f in zip(PRE, ALL)]; Q = go(qm, tq, [a for a, _ in qi], [b for _, b in qi], probe=QL); del qm; mx.clear_cache(); say("Qwen done")
    m, tk = load(s.a.recipient); XP = states(m, tk, fit_t, [0, 6], pp); tri = np.where(sp == "train")[0]; nt = [fx[i] for i in tri]; tm = [neu(f) + "\nFact: " + NM(f) for f in nt]; P1 = np.stack([v[0] for v in states(m, tk, tm, [10], [nametok(tk, t, NM(f))[-1:] for t, f in zip(tm, nt)])[10]])
    su = sorted({facts[i]["subject"] for i in MP}); fd = dict(zip(su, np.random.default_rng(0).integers(0, 5, len(su)))); mf = np.array([fd[facts[i]["subject"]] for i in MP]); ff = np.array([fd.get(f["subject"], -1) if p == "train" else -1 for f, p in zip(fx, sp)]); assert (ff[sp == "train"] >= 0).all() and (ff[sp != "train"] < 0).all()
    ids, pos, en1 = [], [], tk._tokenizer(" Entity", add_special_tokens=False)["input_ids"]; assert len(en1) == 1; enc = lambda t: tk._tokenizer(t, add_special_tokens=False)["input_ids"]
    def hole(f, k): a, b = T0[f["relation"]].split("{subject}"); a = ("Fact: " + a[:1].upper() + a[1:]).rstrip(); p = enc(a); return p + en1 * k + enc(b), len(p) + k - 1
    A = {}
    for nm, (x, y) in dict(L0=(0, 0), L7=(7, 6)).items():
        def sums(k):
            j = np.where(mf == k)[0]; X, Y = np.concatenate([XQ[x][i] for i in j]), np.concatenate([XP[y][i] for i in j]); return [len(X), X.sum(0, dtype=np.float64), Y.sum(0, dtype=np.float64), (X.T @ X).astype(np.float64), (X.T @ Y).astype(np.float64), float((Y.astype(np.float64) ** 2).sum())]
        B = [sums(k) for k in range(5)]; tot = [sum(b[j] for b in B) for j in range(6)]; mp = {k: ridge([tot[j] - B[k][j] for j in range(6)]) for k in range(5)}; mp[-1] = ridge(tot); f5 = np.r_[ff, -np.ones(len(ALL) - n, int)]
        Z = [mp[int(k)](v) for k, v in zip(f5, MS[x])]; h_ = [hole(f, len(z)) for f, z in zip(ALL, Z)]; say(nm, "map ready"); A[nm] = go(m, tk, [a for a, _ in h_], [b for _, b in h_], Z, y, PL, 10); say(nm, "read")
    del XQ, XP; one = s.fit(np.stack([MS[13][i][-1] for i in tri]), P1, "rotation"); te = np.where(sp == "test")[0]; h_ = [hole(fx[i], 1) for i in te]; A["one"] = dict(te=te, txt=go(m, tk, [a for a, _ in h_], [b for _, b in h_], [one(MS[13][i][-1:]) for i in te], 10, (), 10)["txt"])
    e_ = [at(tk, *ques(f)) for f in fx]; A["EN"] = go(m, tk, [a for a, _ in e_], [b for _, b in e_], probe=PL, n_new=10); say("English read"); return dict(Q=Q, A=A, k=[len(z) for z in MS[0]], q7=np.stack([v[-1] for v in MS[7]]))
def analyse(R):
    Q, A = R["Q"], R["A"]; ok = {a: np.array([s.hit(t, f) for t, f in zip(A[a]["txt"], ALL)]) for a in ("L0", "L7")}; en = np.array([s.hit(t, f) for t, f in zip(A["EN"]["txt"], fx)]); tr_, va, te = (np.where(sp == k)[0] for k in ("train", "validation", "test")); lo = 2 if SM else 5
    good = [g for g in np.unique(rel) if all(((rel == g) & (sp == "train") & (ok[a][:n] == b)).sum() >= lo for a in ok for b in (0, 1))]; say("relations", list(map(str, good)))
    acc = {a: ok[a][va].mean() for a in ok}; prim = max(acc, key=acc.get); say("validation answers right", {a: round(100 * v, 1) for a, v in acc.items()}, "PRIMARY", prim); g_ = np.isin(rel, good); res = dict(primary=prim, validation_right=acc, relations=list(map(str, good)))
    subj = np.array([f["subject"] for f in fx]); cib = lambda v, i: boot(lambda w: (w * v).sum() / w.sum(), i)
    def boot(fn, i, B=4000):
        u, iv = np.unique(subj[i], return_inverse=True); r = np.random.default_rng(0); b = [fn(np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[iv].astype(float)) for _ in range(B)]; return [float(fn(np.ones(len(i)))), *map(float, np.nanpercentile(b, [2.5, 97.5]))]
    o1 = np.array([s.hit(t, fx[i]) for t, i in zip(A["one"]["txt"], te)]); res["right_on_test"] = {**{a: cib(ok[a][te].astype(float), te) for a in ok}, "one_state": cib(o1.astype(float), te), "english_name": cib(en[te].astype(float), te), "L7 minus L0": cib(ok["L7"][te].astype(float) - ok["L0"][te], te)}
    kn = en[te]; res["right_when_phi_knows_in_english"] = {a: float(ok[a][te][kn].mean()) for a in ok}; res["right_when_phi_doesnt"] = {a: float(ok[a][te][~kn].mean()) for a in ok}; res["states_per_name"] = float(np.mean([R["k"][i] for i in te]))
    for k in ("right_on_test", "right_when_phi_knows_in_english", "right_when_phi_doesnt", "states_per_name"): say(k, res[k])
    tr_, va, te = (i[g_[i]] for i in (tr_, va, te))
    def aucer(y, i):
        P = [(np.where((rel[i] == g) & (y == 1))[0], np.where((rel[i] == g) & (y == 0))[0]) for g in good]; P = [(a, b) for a, b in P if len(a) and len(b)]
        def f(z): C = [np.sign(z[a][:, None] - z[b][None]) / 2 + .5 for a, b in P]; return lambda w: sum(w[a] @ c @ w[b] for (a, b), c in zip(P, C)) / max(sum(w[a].sum() * w[b].sum() for a, b in P), 1e-9)
        return f
    allrel = np.array([f["relation"] for f in ALL])
    def family(T, y, K):
        """32 candidates trained on y (1 = wrong); returns the validation winner's scores for every row."""
        r, t = rel[tr_], y[tr_]; cen = lambda X: {g: (X[(r == g) & (t == 0)].mean(0) + X[(r == g) & (t == 1)].mean(0)) / 2 for g in good}; rows = np.where(np.isin(allrel[:K], good))[0]; rg = allrel[rows]; pos = np.full(K, -1); pos[rows] = np.arange(len(rows)); cand = {}
        for nm, v in (("conf", 1 - T["conf"]), ("ent", T["ent"])): c = cen(v[tr_]); cand[nm] = v[rows] - np.array([c[g] for g in rg])
        tw = np.where(t == 1, 1., -1.); w = np.sqrt(np.where(t == 1, .5 / t.mean(), .5 / (1 - t.mean())))
        def one(k):
            X = T["S"][k].astype(np.float64); c = cen(X[tr_]); Xa = X[rows] - np.stack([c[g] for g in rg]); Xt = Xa[pos[tr_]]; sd = Xt.std(0) + 1e-6; Xa /= sd; Xw = Xa[pos[tr_]] * w[:, None]; G = Xw @ Xw.T; return {(*k, l): Xa @ (Xw.T @ np.linalg.solve(G + l * np.trace(G) / len(G) * np.eye(len(G)), tw * w)) for l in (.01, .1, 1.)}
        with ThreadPoolExecutor(3) as ex: [cand.update(o) for o in ex.map(one, list(T["S"]))]
        f = aucer(y[va], va); av = {k: f(z[pos[va]])(np.ones(len(va))) for k, z in cand.items()}; b = max(av, key=av.get); full = np.full(K, np.nan); full[rows] = cand[b]; return b, av[b], full
    N = len(ALL); W = {a: (~ok[a][:n]).astype(int) for a in ok}; sel = {}
    for nm, T, y, K in (("phi_check", A[prim], W[prim], N), ("sender_check", Q, W[prim], N), ("other_arm_check", A["L7" if prim == "L0" else "L0"], W["L7" if prim == "L0" else "L0"], N), ("english_ceiling", A["EN"], (~en).astype(int), n)):
        sel[nm] = (*family(T, y, K), y); z = sel[nm][2]; f = aucer(y[te], te)(z[te]); sel[nm] += (f,); res[nm] = dict(chosen=str(sel[nm][0]), validation=sel[nm][1], test=boot(f, te), wrong=int(y[te].sum()), n=len(te)); say(nm, res[nm])
    a, b = sel["phi_check"][4], sel["sender_check"][4]; res["minus_sender"] = boot(lambda w: a(w) - b(w), te); yv, yt = W[prim][va], W[prim][te]
    for nm in ("phi_check", "sender_check"):
        z = sel[nm][2]; th = np.quantile(z[va][yv == 0], .75); fl = z[te] > th; res[nm].update(threshold=float(th), catch=boot(lambda w: (w * fl * yt).sum() / max((w * yt).sum(), 1e-9), te), false_alarm=boot(lambda w: (w * fl * (1 - yt)).sum() / max((w * (1 - yt)).sum(), 1e-9), te), made_up_told_flagged=float(np.nanmean(z[M1][~np.isnan(z[M1])] > th)), made_up_neutral_flagged=float(np.nanmean(z[M2][~np.isnan(z[M2])] > th)), unflagged_right=float((1 - yt)[~fl].mean()), flagged=float(fl.mean())); say(nm, res[nm])
        if nm == "phi_check": flags = fl
    res["made_up_told_right"] = float(ok[prim][M1].mean()); X = R["q7"]; ry = np.r_[np.zeros(n), np.ones(len(MU))]; Xl = X[:n + len(MU)].astype(np.float64); fo = np.random.default_rng(1).integers(0, 5, len(ry)); pr = np.zeros(len(ry))
    for k in range(5): a_, c_ = fo != k, fo == k; mu = Xl[a_].mean(0); G = (Xl[a_] - mu).T @ (Xl[a_] - mu); wt = np.where(ry[a_] == 1, .5 / ry[a_].mean(), .5 / (1 - ry[a_].mean())); pr[c_] = (Xl[c_] - mu) @ np.linalg.solve(G + .1 * np.trace(G) / len(G) * np.eye(len(G)), (Xl[a_] - mu).T @ ((ry[a_] * 2 - 1) * wt))
    p1, p0 = pr[ry == 1], pr[ry == 0]; res["qwen_L7_tells_made_up"] = float((np.sign(p1[:, None] - p0[None]) / 2 + .5).mean()); c = res["phi_check"]; d = res["minus_sender"]
    res["CHECK_WORKS"] = bool(c["test"][0] >= .75 and c["test"][1] >= .70 and c["catch"][0] >= .70 and c["false_alarm"][0] <= .30); res["RECEIVER_ADDS"] = bool(d[0] >= .05 and d[1] > 0)
    for k in ("minus_sender", "made_up_told_right", "qwen_L7_tells_made_up", "CHECK_WORKS", "RECEIVER_ADDS"): say(k, res[k])
    json.dump(res, open(OUT / "check.json", "w"), indent=1); pos1 = dict(zip(np.where(sp == "test")[0], A["one"]["txt"])); fd = dict(zip(te, flags))
    with open(OUT / "raw.jsonl", "w") as fo_:
        for i in np.where(sp != "train")[0]: fo_.write(json.dumps(dict(split=str(sp[i]), subject=fx[i]["subject"], relation=fx[i]["relation"], want=fx[i]["object"], aliases=fx[i]["aliases"], english=A["EN"]["txt"][i], L0=A["L0"]["txt"][i], L7=A["L7"]["txt"][i], one_state=pos1.get(i), wrong=int(W[prim][i]), phi_score=float(sel["phi_check"][2][i]), sender_score=float(sel["sender_check"][2][i]), alarm=int(fd[i]) if i in fd else None, states=R["k"][i]), ensure_ascii=False) + "\n")
        for j, i in enumerate(range(n, N)): fo_.write(json.dumps(dict(split="made_up_told" if j < len(MU) else "made_up_neutral", subject=NM(ALL[i]), relation=ALL[i]["relation"], want=ALL[i]["object"], L0=A["L0"]["txt"][i], L7=A["L7"]["txt"][i], phi_score=float(sel["phi_check"][2][i]), sender_score=float(sel["sender_check"][2][i]))) + "\n")
if __name__ == "__main__":
    say({k: int((sp == k).sum()) for k in ("train", "validation", "test")}, "map facts", len(MP)); pc = OUT / "states.pkl"
    if RE: R = pickle.load(open(pc, "rb"))
    else:
        lk = F0.parent / "concept_gap/.gpu.lock"; os.mkdir(lk)
        try: R = collect()
        finally: os.rmdir(lk)
        pickle.dump(R, open(pc, "wb"))
    analyse(R)
