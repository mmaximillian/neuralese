"""Exp F stage 2, the loop (SPEC_v2.md). The check is frozen: scores and threshold are read from results_v2."""
import sys, os; SMK = "--smoke" in sys.argv; sys.argv = ["x"]
src = open("experiments/full_loop/stage1_v2.py").read().split('if __name__ == "__main__":')[0].replace("__file__", '"experiments/full_loop/stage1_v2.py"'); exec(src)
OUT = F0 / ("results_smoke_loop" if SMK else "results_loop"); OUT.mkdir(exist_ok=True); CK = json.load(open(F0 / "results_v2/check.json")); RW = [json.loads(l) for l in open(F0 / "results_v2/raw.jsonl")]
key = {(f["subject"], f["relation"], f["object"]): f for f in fx}; want = "validation" if SMK else "test"; RT = [r for r in RW if r["split"] == want and r["phi_score"] == r["phi_score"]]; RM = [r for r in RW if r["split"] == "made_up_told"]
if SMK: RT, RM = RT[:80], RM[:10]
mk = {f["name"]: f for f in MU}; IT = [key[r["subject"], r["relation"], r["want"]] for r in RT] + [mk[r["subject"]] for r in RM]; nT = len(RT); RA = RT + RM
def main():
    stm = lambda f: fill(T3[f["relation"]][1], NM(f)) + f" {f['object']}."; m2 = ["Fact: " + stm(f) + "\nFact: " + NM(f) for f in IT]; mp_t = [neu(facts[i]) + "\nFact: " + fill(T0[facts[i]["relation"]], facts[i]["subject"]) + f" {facts[i]['object']}." for i in MP]
    q, tq = load(s.a.donor); m, tk = load(s.a.recipient); pq, pp = [], []
    for t in mp_t:
        a = t.index("\nFact:") + 6; eq, ep = ({v: j for j, (u, v) in enumerate(off(k, t)) if v > a and v > u} for k in (tq, tk)); c = sorted(set(eq) & set(ep)); pq.append([eq[v] for v in c]); pp.append([ep[v] for v in c])
    pk = [[i for i, (u, v) in enumerate(off(tq, t)) if v > 5 and v > u] for t in m2]; XQ = states(q, tq, mp_t, [0, 7], pq); MS = states(q, tq, m2, [0, 7], pk); del q; XP = states(m, tk, mp_t, [0, 6], pp); say("states ready")
    enc = lambda t: tk._tokenizer(t, add_special_tokens=False)["input_ids"]; en1 = enc(" Entity"); A = {}
    def hole(f, k):   # message 2 ends with the name, so the question continues straight from it; templates that open with words get a fresh question line
        a, b = T0[f["relation"]].split("{subject}"); p = enc("Fact:"); return p + en1 * k + (enc(b) if not a else enc(". " + a[:1].upper() + a[1:] + "it" + b)), len(p) + k - 1
    for nm, (x, y) in dict(L0=(0, 0), L7=(7, 6)).items():
        X, Y = np.concatenate(XQ[x]), np.concatenate(XP[y]); f = ridge([len(X), X.sum(0, dtype=np.float64), Y.sum(0, dtype=np.float64), (X.T @ X).astype(np.float64), (X.T @ Y).astype(np.float64), float((Y.astype(np.float64) ** 2).sum())]); del X, Y
        Z = [f(z) for z in MS[x]]; h_ = [hole(t, len(z)) for t, z in zip(IT, Z)]; A[nm] = go(m, tk, [a for a, _ in h_], [b for _, b in h_], Z, y, (), 10)["txt"]; say(nm, "read")
    e = []
    for f in IT: a, b = T0[f["relation"]].split("{subject}"); e.append(enc("Fact: " + stm(f) + "\nFact: " + NM(f) + (b if not a else ". " + a[:1].upper() + a[1:] + "it" + b)))
    A["EN"] = go(m, tk, e, [0] * len(e), n_new=10)["txt"]; k1, k2 = np.array([r["states"] for r in RT]), np.array([len(p) for p in pk]); say("English read")
    base = 1 - np.array([r["wrong"] for r in RT]); ok = {a: np.array([s.hit(t, f) for t, f in zip(v, IT)]).astype(float) for a, v in A.items()}; th = CK["phi_check"]["threshold"]; phi = np.array([r["phi_score"] for r in RA]); snd = np.array([r["sender_score"] for r in RT]); fl = phi[:nT] > th
    if not SMK: assert all(bool(r["alarm"]) == bool(z) for r, z in zip(RT, fl))
    sf = np.zeros(nT, bool); sf[np.argsort(-snd, kind="stable")[:fl.sum()]] = True; p = fl.mean(); sub = np.array([r["subject"] for r in RT]); u, iv = np.unique(sub, return_inverse=True); r_ = np.random.default_rng(0); W = [np.bincount(r_.integers(0, len(u), len(u)), minlength=len(u))[iv] for _ in range(4000)]
    def ci(v): b = [(w * v).sum() / w.sum() for w in W]; return [round(100 * float(x), 1) for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]
    yr = np.array([f["object"].isdigit() for f in IT[:nT]]); res = dict(n=nT, explained=float(p), states_name=float(k1.mean()), states_message2=float(k2[:nT].mean()), english_statement=ci(ok["EN"][:nT]), never=ci(base.astype(float))); res["states_loop"] = float((k1 + fl * k2[:nT]).mean()); res["states_saved"] = 1 - res["states_loop"] / res["states_message2"]
    for a in ("L0", "L7"):
        o = ok[a][:nT]; mix = lambda g: np.where(g, o, base); rnd = p * o + (1 - p) * base; al_ = o; d = dict(always=ci(al_), loop=ci(mix(fl)), sender_choice=ci(mix(sf)), random_choice=ci(rnd), perfect_check=ci(mix(base == 0)), loop_minus_random=ci(mix(fl) - rnd), loop_minus_sender=ci(mix(fl) - mix(sf)), loop_minus_always=ci(mix(fl) - al_), always_years=round(100 * o[yr].mean(), 1), always_words=round(100 * o[~yr].mean(), 1), loop_years=round(100 * mix(fl)[yr].mean(), 1), loop_words=round(100 * mix(fl)[~yr].mean(), 1))
        d["HELPS"] = d["loop_minus_random"][1] > 0 and d["loop_minus_sender"][1] > 0; d["WORTH_IT"] = d["loop_minus_always"][0] >= -5 and res["states_saved"] >= .25; res[a] = d
        if RM: g = phi[nT:]; g = np.nan_to_num(g, nan=1e9) > th; b0 = np.array([s.hit(r["L0"], f) for r, f in zip(RM, IT[nT:])]); o2 = ok[a][nT:]; res[a]["made_up"] = dict(never=round(100 * b0.mean(), 1), always=round(100 * o2.mean(), 1), loop=round(100 * np.where(g, o2, b0).mean(), 1), english=round(100 * ok["EN"][nT:].mean(), 1))
    for k, v in res.items(): say(k, v)
    json.dump(res, open(OUT / "loop.json", "w"), indent=1); open(OUT / "raw.jsonl", "w").write("\n".join(json.dumps(dict(split=r["split"], subject=r["subject"], relation=r["relation"], want=r["want"], name_only=r["L0"], alarm=int((fl[i] if i < nT else phi[i] > th)), sender_pick=int(sf[i]) if i < nT else None, L0=A["L0"][i], L7=A["L7"][i], english=A["EN"][i], states2=int(k2[i])), ensure_ascii=False) for i, r in enumerate(RA)) + "\n")
lk = F0.parent / "concept_gap/.gpu.lock"; os.mkdir(lk)
try: main()
finally: os.rmdir(lk)
