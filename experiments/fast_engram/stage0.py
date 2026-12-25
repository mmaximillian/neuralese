"""Stage 0 gate: Phi-4-mini only (SPEC section 3). --smoke uses 12 dev entities and a tiny grid, and never opens s0."""
import json, sys
import numpy as np, mlx.core as mx
from common import *
from engine import *
SM = "--smoke" in sys.argv; OUT = H / ("results_smoke0" if SM else "results_stage0"); PHI = "microsoft/Phi-4-mini-instruct"; QS = ("q0", "p1", "p2", "p3")
LAY = [8, 10] if SM else [4, 6, 8, 10, 12, 14]; LAM = [.1] if SM else [.001, .01, .1]; AL = {"attr": [1, 2, 4, 8], "replace": [1, 2, 4, 8]}; AL1 = [.25, .5, 1, 2]      # onestep is a reference only (auditor ruling B3)
def neutral(vals):
    c = json.load(open(H.parent / "stranger/data/calibration_en.json"))["train_sentences"]; return [x for x in c if not hit(x.replace("\n", " "), vals)]
def writes(lm, E, don, C, lays):
    """Keys, values (unscaled) and name states for entities E."""
    ctx = [(lm.ids(fill(c, e["name"]), e["name"])) for e in E for c in WRITE_CTX]; S = lm.capture(ctx, lays); n, m = len(E), len(WRITE_CTX)
    key = {l: S[l, "a"].reshape(n, m, -1).mean(1) for l in lays}; own = {l: S[l, "out"].reshape(n, m, -1)[:, 0] for l in lays}
    d = lm.capture([lm.ids(fill("Fact: {X}", f["subject"]), f["subject"]) for f in don], lays); rel = np.array([f["relation"] for f in don]); obj = np.array([f["object"] for f in don]); V = {}
    g, _ = lm.value_grad([fill(T[e["relation"]]["q0"], e["name"]) for e in E], [e["object"] for e in E], [e["name"] for e in E], lays)
    for l in lays:
        X = d[l, "out"]; mu = np.stack([X[(rel == e["relation"]) & (obj == e["object"])].mean(0) for e in E]); rm = np.stack([X[rel == e["relation"]].mean(0) for e in E])
        V["attr", l] = mu - rm; V["replace", l] = mu - own[l]; V["onestep", l] = -g[l] / np.linalg.norm(g[l], axis=1, keepdims=True) * np.linalg.norm(own[l], axis=1, keepdims=True)
    return key, V, own
def leak_pairs(E, seed):
    """(edited, asked): up to 3 other invented names per edit, same relation, different value."""
    r = np.random.default_rng(seed); n = len(E); return [(i, int(j)) for i in range(n) for j in r.permutation([j for j in range(n) if j != i and E[j]["relation"] == E[i]["relation"] and E[j]["object"] != E[i]["object"]])[:3]]
def ask(lm, E, qs=QS): return [(i, q, fill(T[e["relation"]][q], e["name"])) for i, e in enumerate(E) for q in qs]
def recall(lm, E, J, txt):
    h = np.array([hit(t, golds(E[i])) for (i, _, _), t in zip(J, txt)]).reshape(len(E), -1); return h[:, 0], h[:, 1:].mean(1)
def main():
    OUT.mkdir(exist_ok=True); dev, F, don = load_data("dev"); allE = [json.loads(l) for l in open(H / "entities.jsonl")]; vals = list(dict.fromkeys(g for e in allE for g in golds(e)))
    if SM: dev = dev[:12]
    fd, ft = ([f for f in F if f["split"] == s] for s in ("dev", "test")); lm = LM(PHI); w0 = lm.weight_hash(); neu = neutral(vals); neu = neu[:400] if SM else neu; C, nt = lm.second_moment(neu, LAY); say("neutral sentences", len(neu), "tokens", nt)
    key, V, own = writes(lm, dev, don, C, LAY); K = {(l, m): whiten(C[l], key[l], m) for l in LAY for m in LAM}; say("dev writes ready")
    J = ask(lm, dev); it = [lm.ids(p, dev[i]["name"]) for i, _, p in J]; ix = [i for i, _, _ in J]; base = lm.answer(it)[0]; say("dev unmodified", [round(100 * v.mean(), 1) for v in recall(lm, dev, J, base)])
    z = lm.answer(it, LAY[0], np.zeros_like(own[LAY[0]]), K[LAY[0], LAM[0]], ix)[0]; assert z == base, "zero edit changed answers"
    # sweep
    R = []
    for kind, al in AL.items():
        for l in LAY:
            for m in LAM:
                for a in al: tx = lm.answer(it, l, a * V[kind, l], K[l, m], ix)[0]; q, p = recall(lm, dev, J, tx); R.append(dict(kind=kind, layer=l, lam=m, alpha=a, q0=100 * q.mean(), para=100 * p.mean()))
        say(kind, "best on dev", max((r for r in R if r["kind"] == kind), key=lambda r: min(r["q0"] / 70, r["para"] / 50)))
    itr = [lm.ids(realq(f), f["subject"]) for f in fd]; b0 = np.array([hit(t, golds(f), True) for t, f in zip(lm.answer(itr)[0], fd)]); say("dev real facts right, unedited", b0.mean()); rg = np.random.default_rng(3); pick = np.stack([rg.permutation(len(fd))[:20] for _ in dev])
    def coll(r): tx = lm.answer([itr[j] for i in range(len(dev)) for j in pick[i]], r["layer"], r["alpha"] * V[r["kind"], r["layer"]], K[r["layer"], r["lam"]], np.repeat(np.arange(len(dev)), 20))[0]; return 100 * float(np.mean([b0[j].astype(int) - hit(t, golds(fd[j]), True) for t, j in zip(tx, pick.ravel())]))
    dl = leak_pairs(dev, 11); li = [lm.ids(fill(T[dev[j]["relation"]]["q0"], dev[j]["name"]), dev[j]["name"]) for _, j in dl]; lg = lambda tx: 100 * float(np.mean([hit(t, golds(dev[i])) for t, (i, _) in zip(tx, dl)])); lk0 = lg(lm.answer(li)[0])
    def leak(r): return lg(lm.answer(li, r["layer"], r["alpha"] * V[r["kind"], r["layer"]], K[r["layer"], r["lam"]], [i for i, _ in dl])[0]) - lk0
    R.sort(key=lambda r: -min(r["q0"] / 70, r["para"] / 50)); best = None
    for r in R:       # best score among settings with leak <= 10 and collateral <= 3; settings that cannot win are not scored
        r["leak"] = leak(r)
        if r["leak"] <= 10:
            r["collateral"] = coll(r)
            if r["collateral"] <= 3: best = r; break
    if best is None:  # nothing is name-specific: v2 rule, collateral only
        say("no dev setting has leak <= 10 and collateral <= 3; falling back to the collateral rule")
        for r in R:
            r.setdefault("collateral", None); r["collateral"] = coll(r) if r["collateral"] is None else r["collateral"]
            if r["collateral"] <= 3: best = r; break
    best = best or min(R, key=lambda r: r["collateral"]); json.dump(dict(locked=best, sweep=R), open(OUT / "locked.json", "w"), indent=1); say("LOCKED", best)
    np.savez(OUT / "phi_C.npz", C=C[best["layer"]].astype(np.float32))
    l, m, a, kind = (best[k] for k in ("layer", "lam", "alpha", "kind"))
    a1 = max(AL1, key=lambda x: (lambda q, p: min(q.mean() / .7, p.mean() / .5))(*recall(lm, dev, J, lm.answer(it, l, x * V["onestep", l], K[l, m], ix)[0]))); say("onestep reference alpha", a1)
    # real weight edits must be graded the same as row edits (texts can differ: low-precision results depend on batching)
    sub = [j for j, x in enumerate(ix) if x < 10]; r1 = lm.answer([it[j] for j in sub], l, a * V[kind, l], K[l, m], [ix[j] for j in sub])[0]; r2 = lm.answer_dense([[it[j] for j in sub if ix[j] == i] for i in range(min(10, len(dev)))], l, a * V[kind, l], K[l, m])
    bad = sum(hit(x, golds(dev[ix[j]])) != hit(y, golds(dev[ix[j]])) for x, y, j in zip(r1, r2, sub)); say("real weight edit vs row edit: texts differ", sum(x != y for x, y in zip(r1, r2)), "grades differ", bad, "of", len(sub)); assert bad <= 1, "row edit is not equivalent to a weight edit"
    # test, once
    E = dev if SM else load_data("s0")[0]; n = len(E); at = {e["id"]: i for i, e in enumerate(E)}; wr = np.array([at.get(e["wrong_id"], (i + 1) % n) for i, e in enumerate(E)]); key, V, own = writes(lm, E, don, C, [l]); K = whiten(C[l], key[l], m); D = a * V[kind, l]
    rnd = np.random.default_rng(7).normal(size=D.shape); rnd *= np.linalg.norm(D, axis=1, keepdims=True) / np.linalg.norm(rnd, axis=1, keepdims=True)
    P0 = [fill(T[e["relation"]]["q0"], e["name"]) for e in E]; nm = [e["name"] for e in E]; hn = np.linalg.norm(own[l], axis=1, keepdims=True); u = np.zeros_like(own[l]); m1 = m2 = 0
    for t in range(1, 21):      # Adam reference: 20 steps, delta clamped to 4 x the state's norm. Not eligible for the gate
        g, ls = lm.value_grad(P0, [e["object"] for e in E], nm, [l], {l: (u * hn).astype(np.float32)}); g = g[l] * hn; m1, m2 = .9 * m1 + .1 * g, .999 * m2 + .001 * g * g; u = u - .005 * (m1 / (1 - .9 ** t)) / (np.sqrt(m2 / (1 - .999 ** t)) + 1e-8); u *= np.minimum(1, 4 / np.linalg.norm(u, axis=1, keepdims=True))
    say("iterative reference loss", ls.mean()); J = ask(lm, E); it = [lm.ids(p, E[i]["name"]) for i, _, p in J]; ix = np.array([i for i, _, _ in J]); raw = []; S = {}
    told = [fill(T[E[i]["relation"]]["told"], E[i]["name"], E[i]["object"]) + "\n" + p for i, _, p in J]
    arms = dict(unmodified=None, phi_own=(D, K, ix), wrong_entity=(D, K, wr[ix]), random_value_true_key=(rnd, K, ix), true_key_wrong_value=(D[wr], K, ix), iterative_reference=(u * hn, K, ix), onestep_reference=(a1 * V["onestep", l], K, ix), english_explanation="told")
    def log(arm, tx, gn, idx=None):
        for (i, q, p), t, g in zip(J, tx, gn): e = E[i]; w = E[wr[i]]; raw.append(dict(arm=arm, id=e["id"], name=e["name"], relation=e["relation"], cluster=e["cluster"], query=q, prompt=told[len(raw) % len(J)] if arm == "english_explanation" else p, want=e["object"], golds=golds(e), other_value=w["object"], other_golds=golds(w), got=t, gain=round(float(g), 4), hit=int(hit(t, golds(e))), hit_start=int(hit(t, golds(e), True)), hit_other=int(hit(t, golds(w)))))
        S[arm] = recall(lm, E, J, tx)
    for arm, x in arms.items(): tx, gn, _ = lm.answer(it) if x is None else lm.answer([lm.ids(p, E[i]["name"]) for (i, _, _), p in zip(J, told)]) if x == "told" else lm.answer(it, l, *x); log(arm, tx, gn); say(arm, [round(100 * v.mean(), 1) for v in S[arm]])
    log("phi_own_real_weights", lm.answer_dense([it[4 * i:4 * i + 4] for i in range(n)], l, D, K), [0] * len(J)); say("phi_own_real_weights", [round(100 * v.mean(), 1) for v in S["phi_own_real_weights"]])
    # collateral: every edit x every real test fact
    itr = [lm.ids(realq(f), f["subject"]) for f in ft]; b = lm.answer(itr)[0]; ok = np.array([hit(t, golds(f), True) for t, f in zip(b, ft)]); col = []; nf = len(ft)
    def collat(arm, sets, names):
        tx, _, gm = lm.answer(itr * len(sets), l, D, K, np.repeat(np.array(sets), nf, 0)); h = np.array([hit(t, golds(f), True) for t, f in zip(tx, ft * len(sets))]).reshape(len(sets), nf)
        for j, t in enumerate(tx): f = ft[j % nf]; col.append(dict(arm=arm, edit_id=names[j // nf], real_id=f["id"], relation=f["relation"], object=f["object"], prompt=realq(f), golds=golds(f), got_unedited=b[j % nf], got_edited=t, max_gain=round(float(gm[j]), 4), hit_unedited=int(ok[j % nf]), hit_edited=int(h[j // nf, j % nf])))
        return 100 * (ok[None].astype(int) - h).mean(1)
    dr = collat("single", [[i] for i in range(n)], [e["id"] for e in E]); say("collateral", dr.mean(), "worst edit", dr.max(), "unedited right", ok.mean()); res = dict(locked=best, weight_edit_mismatches=bad, unedited_real_right=float(ok.mean()))
    # leak to other names, neutral loss, stacking
    r = np.random.default_rng(5); L = leak_pairs(E, 5)
    tx, gn, _ = lm.answer([lm.ids(P0[j], nm[j]) for _, j in L], l, D, K, [i for i, _ in L]); lk = [hit(t, golds(E[i])) for t, (i, _) in zip(tx, L)]; un = {j: raw[4 * j]["got"] for j in range(n)}; lk0 = [hit(un[j], golds(E[i])) for i, j in L]; res["leak_to_other_names"] = dict(edited=100 * float(np.mean(lk)), unedited=100 * float(np.mean(lk0)), rise=boot(np.array(lk).astype(int) - np.array(lk0), [E[i]["cluster"] for i, _ in L]), pairs=len(L)); res["NAME_SPECIFIC"] = bool(res["leak_to_other_names"]["rise"][0] < 10)
    raw += [dict(arm="leak", id=E[i]["id"], asked=E[j]["id"], prompt=P0[j], golds=golds(E[i]), got=t, got_unedited=un[j], gain=round(float(g), 4), hit=int(h)) for (i, j), t, g, h in zip(L, tx, gn, lk)]
    si = [lm.ids(x) for x in neu[-200:] if len(lm.ids(x)[0]) > 5]; pk = np.concatenate([r.permutation(len(si))[:5] for _ in range(n)]); nl0 = lm.nll(si); nl = lm.nll([si[j] for j in pk], l, D, K, np.repeat(np.arange(n), 5)); res["neutral_loss_change"] = float((nl - nl0[pk]).mean())
    for sz in (5, 20):
        o = r.permutation(n); G = [o[k:k + sz] for k in range(0, n - sz + 1, sz)]
        if not G: continue
        g_of = {int(i): k for k, g in enumerate(G) for i in g}; jj = [j for j, x in enumerate(ix) if int(x) in g_of]; tx, gn, _ = lm.answer([it[j] for j in jj], l, D, K, np.stack([G[g_of[int(ix[j])]] for j in jj])); h = np.array([hit(t, golds(E[ix[j]])) for t, j in zip(tx, jj)]).reshape(-1, 4)
        raw += [dict(arm=f"stack{sz}", id=E[ix[j]]["id"], group=g_of[int(ix[j])], cluster=E[ix[j]]["cluster"], query=J[j][1], prompt=J[j][2], golds=golds(E[ix[j]]), got=t, gain=round(float(g), 4), hit=int(hit(t, golds(E[ix[j]])))) for t, g, j in zip(tx, gn, jj)]
        res[f"stack{sz}"] = dict(q0=100 * float(h[:, 0].mean()), para=100 * float(h[:, 1:].mean()), collateral=float(collat(f"stack{sz}", G, [f"stack{sz}-g{k}" for k in range(len(G))]).mean())); say("stack", sz, res[f"stack{sz}"])
    cl = np.array([e["cluster"] for e in E]); res["arms"] = {k: dict(q0=boot(v[0], cl), para=boot(v[1], cl)) for k, v in S.items()}; o = [x for x in raw if x["arm"] == "true_key_wrong_value"]; res["follows_other_value"] = 100 * float(np.mean([x["hit_other"] for x in o])); res["other_value_rate_unmodified"] = 100 * float(np.mean([x["hit_other"] for x in raw if x["arm"] == "unmodified"])); B_ = np.array([[x["hit_unedited"], x["hit_edited"]] for x in col if x["arm"] == "single"]).reshape(n, nf, 2); d_ = B_[..., 0] - B_[..., 1]; same = np.array([f["relation"] in T for f in ft]); tg = {" ".join(norm(e["object"])) for e in E}; dis = np.array([" ".join(norm(f["object"])) not in tg for f in ft])
    res["collateral"] = dict(mean=boot(dr / 100, cl), p95=float(np.percentile(dr, 95)), worst=float(dr.max()), gross_right_to_wrong=100 * float((d_ == 1).mean()), other_10_relations=100 * float(d_[:, ~same].mean()), same_6_relations=100 * float(d_[:, same].mean()), object_disjoint=100 * float(d_[:, dis].mean()))
    res["starts_with_score"] = {k: [round(100 * float(np.mean([x["hit_start"] for x in raw if x["arm"] == k and (x["query"] == "q0") == z])), 1) for z in (True, False)] for k in S}; res["per_query"] = {k: {q: round(100 * float(np.mean([x["hit"] for x in raw if x["arm"] == k and x["query"] == q])), 1) for q in QS} for k in S}
    def margin(k):       # best control re-picked inside each draw
        u_, iv = np.unique(cl, return_inverse=True); c = np.bincount(iv); s_ = lambda v: np.bincount(iv, np.asarray(v, float)); X = np.stack([s_(S[x][k]) for x in ("phi_own", "unmodified", "wrong_entity", "random_value_true_key")]); w = np.random.default_rng(0).integers(0, len(u_), (10000, len(u_))); f = X[:, w].sum(2) / c[w].sum(1); d = 100 * (f[0] - f[1:].max(0)); pt = X.sum(1) / c.sum(); return [round(float(v), 1) for v in (100 * (pt[0] - pt[1:].max()), *np.percentile(d, [2.5, 97.5]))]
    res["margin_q0"], res["margin_para"] = margin(0), margin(1); A = res["arms"]["phi_own"]; res["conditions"] = c = dict(q0=min(100 * S[k][0].mean() for k in ("phi_own", "phi_own_real_weights")) >= 70, para=min(100 * S[k][1].mean() for k in ("phi_own", "phi_own_real_weights")) >= 50, collateral=dr.mean() < 5, collateral_p95=np.percentile(dr, 95) < 10, margins=res["margin_q0"][1] > 0 and res["margin_para"][1] > 0); c = res["conditions"] = {k: bool(v) for k, v in c.items()}; res["GATE"] = all(c.values()) and not SM
    for nme, X in (("raw", raw), ("collateral", col)): open(OUT / f"{nme}.jsonl", "w").write("\n".join(json.dumps(x, ensure_ascii=False) for x in X) + "\n")
    assert lm.weight_hash() == w0, "a Phi weight changed"; res["phi_weights_unchanged"] = True
    json.dump(res, open(OUT / "verdict.json", "w"), indent=1); say(json.dumps(res, indent=1))
if __name__ == "__main__":
    with gpu(): main()
