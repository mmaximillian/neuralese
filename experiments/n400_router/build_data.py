"""Builds data.jsonl and splits.json (CPU only, no model). Usage: python build_data.py"""
import collections, hashlib, json, random, re, unicodedata
from pathlib import Path
from datasets import load_dataset

H = Path(__file__).resolve().parent
EXT = Path("/Users/guyma/code/curiosities/uor/data/external")
SEED = 4004
rng = random.Random(SEED)

def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return " ".join(re.findall(r"\w+", s))

def bare(s):
    return norm(re.sub(r"\(.*?\)", "", s.replace("_", " ")))

STOP = set("the of and in a an to for on at by with from list history".split())
BAD = re.compile(r"\b(passage|article|paragraph|text|according to the|the author|mentioned|listed)\b", re.I)
PRON = re.compile(r"\b(he|she|his|her|him|they|their|them|it|its|this|these|those)\b", re.I)

def split_clusters(items, fracs, r):
    """Assigns whole clusters to splits until each split's share of items is met."""
    by = collections.defaultdict(list)
    for it in items: by[it["cluster"]].append(it)
    ks = sorted(by); r.shuffle(ks); n = len(items); done = 0
    for k in ks:
        x = done / n; acc = 0
        for name, f in fracs:
            acc += f
            if x < acc: break
        for it in by[k]: it["split"] = name
        done += len(by[k])

# ---- Regime A: factual, SQuAD questions that name their article's title and contain no pronoun
sq = load_dataset("rajpurkar/squad")
cand, titles = collections.defaultdict(list), set()
for sp in sq:
    d = sq[sp]
    for i, t, q, c, a in zip(d["id"], d["title"], d["question"], d["context"], d["answers"]):
        titles.add(bare(t)); q = " ".join(q.split())
        w = [x for x in norm(t.replace("_", " ")).split() if x not in STOP and len(x) > 2]
        qt = norm(q).split()
        if not w or not all(x in qt for x in w) or BAD.search(q) or PRON.search(q): continue
        if not 5 <= len(qt) <= 40 or min(len(norm(x).split()) for x in a["text"]) > 6 or not norm(a["text"][0]): continue
        cand[t].append(dict(id="A-" + i, regime="A", kind="factual", cluster="A:" + t, question=q, golds=sorted(set(a["text"])), context=[c]))
A, seenq = [], set()
for t in sorted(cand):
    L = cand[t]; rng.shuffle(L); k = 0
    for it in L:
        if k == 7: break
        if norm(it["question"]) in seenq: continue
        seenq.add(norm(it["question"])); A.append(it); k += 1

# ---- Regime B: multi-hop, HotpotQA validation, yes/no removed, clusters = connected gold titles
hp = json.load(open(EXT / "hotpotqa/validation.json"))
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
B = []
for h in hp:
    g = sorted({t for t, _ in h["supporting_facts"]}); q = " ".join(h["question"].split())
    if h["answer"] in ("yes", "no") or not norm(h["answer"]) or len(norm(h["answer"]).split()) > 6: continue
    if any(bare(t) in titles for t in g) or norm(q) in seenq or len(norm(q).split()) > 45: continue
    seenq.add(norm(q))
    for t in g: par[find(t)] = find(g[0])
    ctx = {t: "".join(s) for t, s in h["context"]}
    B.append(dict(id="B-" + h["_id"], regime="B", kind=h["type"], cluster=g[0], question=q, golds=[h["answer"]], context=[ctx[t] for t in g if t in ctx]))
for b in B: b["cluster"] = "B:" + find(b["cluster"])
rng.shuffle(B); B = B[:2400]

# ---- Regime C: held-out domain. Real facts (true premise), false premise, invented entity. Same templates.
facts = [json.loads(l) for l in open(H.parent / "deep_name/data/facts.jsonl")]
by = collections.defaultdict(dict)
for f in facts: by[f["subject"]].setdefault(f["relation"], f)
abq = " | ".join(" " + norm(x["question"]) + " " for x in A + B)
core = lambda s: re.sub(r"^the (novel|film|book) ", "", s)
free = lambda s: f" {norm(core(s))} " not in abq
golds = lambda f: sorted({f["object"], *f["aliases"]})
C = []
def add(kind, rel, subj, q, g, extra=None):
    C.append(dict(id=f"C-{len(C):04d}", regime="C", kind=kind, relation=rel, cluster="C:" + norm(core(subj)), subject=subj, question=q, golds=g, context=[], **(extra or {})))
QT = {"novel": "In what year was the novel {x} by {p} first published?", "film": "In what year was the film {x}, directed by {p}, released?"}
W = {}
for kind, a, y in (("novel", "author", "publication year"), ("film", "director", "release year")):
    S = [s for s in sorted(by) if a in by[s] and y in by[s] and s.startswith(f"the {kind} ") and free(s)]
    rng.shuffle(S); W[kind] = S; half = len(S) // 2
    ppl = [by[s][a] for s in S]
    for i, s in enumerate(S):
        true_p = by[s][a]
        if i < half:
            add("true_premise", y, s, QT[kind].format(x=core(s), p=true_p["object"]), golds(by[s][y]), dict(asked=true_p["object"]))
        else:
            ok = {norm(z) for z in golds(true_p)}
            while True:
                p = rng.choice(ppl)
                if not ok & {norm(z) for z in golds(p)}: break
            add("false_premise", y, s, QT[kind].format(x=core(s), p=p["object"]), [], dict(asked=p["object"], true_person=true_p["object"]))
SIMPLE = {"director": "Who directed the film {x}?", "author": "Who is the author of the book {x}?", "place of birth": "In which city was {x} born?",
          "country": "In which country is {x} located?", "founding year": "In what year was {x} founded?", "birth year": "In what year was {x} born?"}
used = {c["cluster"] for c in C}; quota = {"director": 90, "author": 90, "place of birth": 90, "country": 120, "founding year": 60, "birth year": 90}
for r, k in quota.items():
    S = [s for s in sorted(by) if r in by[s] and free(s) and "C:" + norm(core(s)) not in used]
    rng.shuffle(S)
    for s in S[:k]:
        used.add("C:" + norm(core(s))); add("real_simple", r, s, SIMPLE[r].format(x=core(s)), golds(by[s][r]))

# invented names, checked against every local title and alias list
known = {bare(f["subject"]) for f in facts} | {bare(core(f["subject"])) for f in facts} | titles | {bare(t) for h in hp for t, _ in h["context"]}
alias_txt = (EXT / "2wikimultihop/data_ids/data_ids/id_aliases.json").read_text()
for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', alias_txt):
    known.add(bare(json.loads(m.group(0))))
FN = "Mirela Tobias Annika Leopold Rosalind Emeric Katya Desmond Ilse Corwin Paloma Edvard Noemi Alaric Beatrix Henrik Salome Marcus Yvette Anton".split()
L1, L2 = "Vash Torn Quill Brack Hald Merro Lund Skar Pell Drev Osk Varn Hesk Tolm Greb".split(), "enko ovic wick mere strand ley quist ander orne ellis sson hart".split()
ADJ = "Hollow Copper Silent Winter Burning Glass Forgotten Salt Crooked Amber Pale Iron Distant Broken Velvet".split()
NOUN = "Orchard Lantern Harbor Ledger Meridian Causeway Aviary Threshold Regatta Almanac Quarry Parish Estuary Sonata Viaduct".split()
PRE, SUF = "Kel Dor Brae Tam Ulv Sar Wex Ost Fen Mor Lis Ged".split(), "havik minster valla bourne ograd stead ingen dorf mouth ary".split()
person = lambda: f"{rng.choice(FN)} {rng.choice(L1)}{rng.choice(L2)}"
title = lambda: rng.choice(["The {a} {n}", "{a} {n}", "The {n} of {p}"]).format(a=rng.choice(ADJ), n=rng.choice(NOUN), p=rng.choice(PRE) + rng.choice(SUF))
place = lambda: rng.choice(PRE) + rng.choice(SUF)
def fresh(fn):
    while True:
        x = fn()
        if bare(x) not in known: known.add(bare(x)); return x
for kind, y, k in (("novel", "publication year", 110), ("film", "release year", 30)):
    for _ in range(k):
        x = fresh(title); p = fresh(person); add("invented", y, x, QT[kind].format(x=x, p=p), [], dict(asked=p))
for r, k in (("director", 25), ("author", 25), ("place of birth", 25), ("country", 35), ("founding year", 15), ("birth year", 25)):
    for _ in range(k):
        x = fresh({"director": title, "author": title, "place of birth": person, "birth year": person, "country": place}.get(r, lambda: "University of " + place()))
        add("invented", r, x, SIMPLE[r].format(x=x), [])

for items, fr in ((A, (("train", .45), ("val", .15), ("test", .40))), (B, (("train", .45), ("val", .15), ("test", .40))), (C, (("dev", .30), ("test", .70)))):
    split_clusters(items, fr, rng)
D = A + B + C
cl = collections.defaultdict(set)
for x in D: cl[x["cluster"]].add(x["split"])
assert all(len(v) == 1 for v in cl.values()), "cluster crosses splits"
assert len({x["id"] for x in D}) == len(D) and len({norm(x["question"]) for x in D}) == len(D)
with open(H / "data.jsonl", "w") as fo:
    for x in D: fo.write(json.dumps(x, ensure_ascii=False) + "\n")
sha = lambda ids: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
out = dict(seed=SEED, data_sha256=hashlib.sha256((H / "data.jsonl").read_bytes()).hexdigest())
for r in "ABC":
    for s in ("train", "val", "dev", "test"):
        X = [x for x in D if x["regime"] == r and x["split"] == s]
        if X: out[f"{r}_{s}"] = dict(n=len(X), clusters=len({x["cluster"] for x in X}), kinds=dict(collections.Counter(x["kind"] for x in X)), sha256=sha(x["id"] for x in X))
out["all_test_sha256"] = sha(x["id"] for x in D if x["split"] == "test")
json.dump(out, open(H / "splits.json", "w"), indent=1)
print(json.dumps(out, indent=1))
