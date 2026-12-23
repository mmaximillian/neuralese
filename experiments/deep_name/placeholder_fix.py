"""Does one word before the placeholder fix it? Validation facts only; layers and map stay as locked in step 0."""
import sys, os, json, collections; sys.argv = ["x"]; sys.path.insert(0, "experiments/deep_name")
import step0 as s, numpy as np
from mlx_lm import load
facts = [json.loads(l) for l in open(s.H / "data/facts.jsonl")]; ours = {s.norm(s.re.sub(r"\(.*?\)", "", json.loads(l)["name"])) for l in open(s.H.parent / "concept_gap/entities.jsonl")}
facts = [f for f in facts if s.norm(s.re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]
D, P = (np.load(s.H / f"cache/{n}_{len(facts)}.npz") for n in ("Qwen3-4B-Instruct-2507", "Phi-4-mini-instruct"))
ok = [s.hit(a, f) and s.hit(b, f) for a, b, f in zip(D["txt"].tolist(), P["txt"].tolist(), facts)]
tr, va = ([i for i, f in enumerate(facts) if ok[i] and f["split"] == k] for k in ("train", "validation"))
X, Y = D["L13"], P["L10"]; V = s.pairs(va, facts, 240, 7); d = [p[0] for p in V]; Z = {"map": s.fit(X[tr], Y[tr], "rotation")(X[d]), "self": Y[d], "random": s.fit(X[tr], Y[tr], "random")(X[d])}
lock = s.H.parent / "concept_gap/.gpu.lock"; os.mkdir(lock)
try:
    model, tok = load(s.a.recipient); T0 = dict(s.TPL); res = {}
    for nm, pre in (("no prefix", ""), ("'Fact: '", "Fact: "), ("'Question: '", "Question: ")):
        s.TPL.update({k: pre + (v if v.startswith("{") else v[0].upper() + v[1:]) for k, v in T0.items()})
        for arm in ("map", "self") + (("random",) if pre == "Fact: " else ()):
            txt = s.run(model, tok, [s.encode(tok, facts[r], "Entity") for _, r in V], layer=10, vecs=Z[arm])[0]; h = np.array([s.hit(t, facts[i]) for t, i in zip(txt, d)]); first = np.array([T0[facts[i]["relation"]].startswith("{") for i in d])
            res[f"{nm}/{arm}"] = [s.ci(h), round(100 * h[first].mean(), 1), round(100 * h[~first].mean(), 1)]; print(f"{nm:14s} {arm:7s} all {s.ci(h)} | subject-first {100*h[first].mean():.0f}% (n={first.sum()}) | subject-later {100*h[~first].mean():.0f}% (n={(~first).sum()})", flush=True)
    s.TPL.update(T0); json.dump(res, open(s.OUT / "placeholder_fix.json", "w"), indent=1)
finally: os.rmdir(lock)
