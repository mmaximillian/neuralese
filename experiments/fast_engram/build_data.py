"""CPU only. Builds invented entities, donors, collateral facts and the split lock. Uses recall texts cached by Exp D."""
import collections, json, random, re, sys
import numpy as np
from common import H, T, golds, hit, norm, sha
R = H.parent; r = random.Random(20261223)
facts = [json.loads(l) for l in open(R / "deep_name/data/facts.jsonl")]
n1 = lambda s: re.sub(r"^(the|a|an) ", "", " ".join(norm(s)))
ours = {n1(re.sub(r"\(.*?\)", "", json.loads(l)["name"])) for l in open(R / "concept_gap/entities.jsonl")}
facts = [f for f in facts if n1(re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]      # same filter as Exp D, so cache rows line up
txt = {k: np.load(R / f"deep_name/cache/{n}_{len(facts)}.npz")["txt"].tolist() for k, n in (("phi", "Phi-4-mini-instruct"), ("qwen", "Qwen3-4B-Instruct-2507"))}
known = {k: [hit(t, golds(f), start=True) for t, f in zip(v, facts)] for k, v in txt.items()}
for i, f in enumerate(facts): f.update(phi=known["phi"][i], qwen=known["qwen"][i])
RELS = list(T)
donors = [f for f in facts if f["relation"] in RELS and f["split"] == "train" and f["phi"] and f["qwen"]]
cnt = collections.Counter((f["relation"], f["object"]) for f in donors); al = {(f["relation"], f["object"]): f["aliases"] for f in donors}
vals = {k: sorted(o for (rel, o), c in cnt.items() if rel == k and c >= 2) for k in RELS}
# two values of one relation may not share an accepted answer (Queens, Brooklyn, Manhattan and New York City did): keep the one with most donors
gs = lambda k, o: {n1(g) for g in golds(dict(relation=k, object=o, aliases=al[k, o], subject=""))}
for k in RELS:
    keep = []
    for o in sorted(vals[k], key=lambda o: (-cnt[k, o], o)):
        if not any(gs(k, o) & gs(k, p) for p in keep): keep.append(o)
        else: print("dropped", k, o)
    vals[k] = sorted(keep)
A = "Bram Cald Dorv Eskel Farn Grev Hald Ister Jask Korv Lond Morv Nesk Orvel Prend Quill Rusk Skel Thorv Ulm Varn Wend Yarr Zeph Blen Chond Drax Fenk Glim Hroth Jund Kesk Lirv Mosk Nurv Pelth".split()
B = "abine aldo amir anth arrow edda elle endor essa ibel idge ilio immon inda olph omir onna orro uley umbra ustan yline aquil ebrand ithor ovane uxley ozar ydris empta".split()
other = " ".join(p.read_text(errors="ignore") for d in ("deep_name", "full_loop", "concept_gap", "subtext", "subtext_v2") for p in (R / d).rglob("*.jsonl")).lower(); cal = json.load(open(R / "stranger/data/calibration_en.json")); other += " ".join(cal["train_sentences"]).lower() + (R / "stranger/data/test_set.json").read_text().lower()
used = set()
def word():      # every invented word is used once in the whole experiment, so no two names share any word
    while True:
        w = r.choice(A) + r.choice(B)
        if w not in used and w.lower() not in other: used.add(w); return w
def name(k): return {"author": "the novel ", "director": "the film ", "country": "the town of "}.get(k, "") + (word() if k == "country" else word() + " " + word())
E_ = []
for k in RELS:
    v = vals[k][:]; r.shuffle(v); n = len(v)
    for i, o in enumerate(v):
        sp = "dev" if i < round(n * .2) else ("s0" if i < round(n * .6) else "s1")      # target values are disjoint across dev, s0 and s1
        for _ in range(2): E_.append(dict(name=name(k), relation=k, object=o, aliases=al[k, o], split=sp, cluster=f"{k}|{o}", n_donors=cnt[k, o]))
r.shuffle(E_)
for sp in ("dev", "s0", "s1"):
    S = [e for e in E_ if e["split"] == sp]
    for i, e in enumerate(S): e["id"] = f"{sp}-{i:03d}"
    for i, e in enumerate(S):      # wrong_entity: same relation, different value, same split
        c = [x for x in S if x["relation"] == e["relation"] and not {n1(g) for g in golds(x)} & {n1(g) for g in golds(e)}]; e["wrong_id"] = r.choice(c)["id"]
# collateral facts: known by Phi, never donors; "dev" from the validation split, "test" from the test split (relations and objects may overlap the targets; overlap is reported separately)
dsub = {n1(f["subject"]) for f in donors}; real = []
for sp, src in (("dev", "validation"), ("test", "test")):
    P = [f for f in facts if f["split"] == src and f["phi"] and n1(f["subject"]) not in dsub]; seen = set(); by = collections.defaultdict(list)
    r.shuffle(P); [by[f["relation"]].append(f) for f in P if not (n1(f["subject"]) in seen or seen.add(n1(f["subject"])))]
    out = []
    while len(out) < 100:
        for k in sorted(by):
            if by[k] and len(out) < 100: out.append(by[k].pop())
    real += [dict(id=f"real-{sp}-{i:03d}", split=sp, **{k: f[k] for k in ("fact_id", "subject", "relation", "object", "aliases")}) for i, f in enumerate(out)]
w = lambda n, X: open(H / n, "w").write("\n".join(json.dumps(x, ensure_ascii=False) for x in X) + "\n")
w("entities.jsonl", E_); w("real_facts.jsonl", real); w("donors.jsonl", [{k: f[k] for k in ("fact_id", "subject", "relation", "object", "aliases")} for f in donors if cnt[f["relation"], f["object"]] >= 1])
lock = {sp + "_sha256": sha([e["id"] + "|" + e["name"] + "|" + e["object"] for e in E_ if e["split"] == sp]) for sp in ("dev", "s0", "s1")}
lock["real_test_sha256"], lock["real_dev_sha256"] = (sha([f["id"] + "|" + f["subject"] + "|" + f["object"] for f in real if f["split"] == k]) for k in ("test", "dev")); lock["donors_sha256"] = sha([f'{f["fact_id"]}|{f["subject"]}|{f["object"]}' for f in donors])
lock["counts"] = {sp: dict(entities=sum(e["split"] == sp for e in E_), values=len({e["cluster"] for e in E_ if e["split"] == sp}), by_relation=dict(collections.Counter(e["relation"] for e in E_ if e["split"] == sp))) for sp in ("dev", "s0", "s1")}
lock["donors"] = len(donors); json.dump(lock, open(H / "splits.json", "w"), indent=1); print(json.dumps(lock, indent=1))
print(collections.Counter(f["relation"] for f in real if f["split"] == "test")); [print(e) for e in E_[:8]]
vs = {sp: {e["cluster"] for e in E_ if e["split"] == sp} for sp in ("dev", "s0", "s1")}; assert not (vs["dev"] & vs["s0"] or vs["dev"] & vs["s1"] or vs["s0"] & vs["s1"])
lw = [e["name"].split()[-1] for e in E_]; assert len(set(lw)) == len(lw), "last word reused"; assert all(e["name"].isascii() for e in E_)
for k in RELS:
    for i, a in enumerate(vals[k]):
        for b in vals[k][i + 1:]: assert not gs(k, a) & gs(k, b), (a, b)
import itertools; obj = {sp: {n1(e["object"]) for e in E_ if e["split"] == sp} for sp in vs}; print("objects shared across splits (country vs citizenship)", {f"{a}/{b}": sorted(obj[a] & obj[b]) for a, b in itertools.combinations(obj, 2)})
allg = list(dict.fromkeys(g for e in E_ for g in golds(e))); print("calibration sentences kept", sum(not hit(c.replace(chr(10), " "), allg) for c in cal["train_sentences"]))
