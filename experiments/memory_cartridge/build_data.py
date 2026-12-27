"""CPU only. Builds FRESH invented names strictly disjoint from Thread 3 (fast_engram) dev/s0/s1,
a disjoint synthetic background pool (bg_entities.jsonl) for contrastive keys & entity-focused map alignment,
fresh real collateral facts disjoint from Thread 3's real_facts.jsonl, and splits.json SHA-256 lock."""
import collections, itertools, json, random, re
import numpy as np
from common import H, R, T, golds, hit, norm, sha

SEED = 20261226
r = random.Random(SEED)
n1 = lambda s: re.sub(r"^(the|a|an) ", "", " ".join(norm(s)))

# Load deep_name facts and cached recall outputs (CPU only, no model loaded)
facts = [json.loads(l) for l in open(R / "deep_name/data/facts.jsonl")]
ours = {n1(re.sub(r"\(.*?\)", "", json.loads(l)["name"])) for l in open(R / "concept_gap/entities.jsonl")}
facts = [f for f in facts if n1(re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]
txt = {k: np.load(R / f"deep_name/cache/{n}_{len(facts)}.npz")["txt"].tolist()
       for k, n in (("phi", "Phi-4-mini-instruct"), ("qwen", "Qwen3-4B-Instruct-2507"))}
known = {k: [hit(t, golds(f), start=True) for t, f in zip(v, facts)] for k, v in txt.items()}
for i, f in enumerate(facts):
    f.update(phi=known["phi"][i], qwen=known["qwen"][i])

RELS = list(T)
donors = [f for f in facts if f["relation"] in RELS and f["split"] == "train" and f["phi"] and f["qwen"]]
cnt = collections.Counter((f["relation"], f["object"]) for f in donors)
al = {(f["relation"], f["object"]): f["aliases"] for f in donors}
vals = {k: sorted(o for (rel, o), c in cnt.items() if rel == k and c >= 2) for k in RELS}
gs = lambda k, o: {n1(g) for g in golds(dict(relation=k, object=o, aliases=al[k, o], subject=""))}
for k in RELS:
    keep = []
    for o in sorted(vals[k], key=lambda o: (-cnt[k, o], o)):
        if not any(gs(k, o) & gs(k, p) for p in keep):
            keep.append(o)
    vals[k] = sorted(keep)
assert sum(len(v) for v in vals.values()) == 176, {k: len(v) for k, v in vals.items()}

# Completely FRESH syllable banks disjoint from Thread 3's fast_engram A and B!
# Thread 3 A: Bram Cald Dorv Eskel Farn Grev Hald Ister Jask Korv Lond Morv Nesk Orvel Prend Quill Rusk Skel Thorv Ulm Varn Wend Yarr Zeph Blen Chond Drax Fenk Glim Hroth Jund Kesk Lirv Mosk Nurv Pelth
# Thread 3 B: abine aldo amir anth arrow edda elle endor essa ibel idge ilio immon inda olph omir onna orro uley umbra ustan yline aquil ebrand ithor ovane uxley ozar ydris empta
A_T3 = set("Bram Cald Dorv Eskel Farn Grev Hald Ister Jask Korv Lond Morv Nesk Orvel Prend Quill Rusk Skel Thorv Ulm Varn Wend Yarr Zeph Blen Chond Drax Fenk Glim Hroth Jund Kesk Lirv Mosk Nurv Pelth".lower().split())
B_T3 = set("abine aldo amir anth arrow edda elle endor essa ibel idge ilio immon inda olph omir onna orro uley umbra ustan yline aquil ebrand ithor ovane uxley ozar ydris empta".lower().split())

A_NEW = "Alvr Benv Cadr Delm Frol Griv Hest Isor Jelm Kald Lorm Mire Nald Oren Palt Qorv Relm Sarn Tolv Ustr Velk Worn Xalv Yorn Zeld Brun Cest Drav Fend Gort Helv Jorv Kren".split()
B_NEW = "ador alen arin asen elis enor erik esia icol ifar igon ilas inor ires obar olin omin opel oren otis ubar ulen unar uris uvel ylon ynor yris avel ecil igel omal ulis ebor".split()

# Disjoint check on syllables themselves
assert not ({x.lower() for x in A_NEW} & A_T3), "A syllable overlap with Thread 3"
assert not ({x.lower() for x in B_NEW} & B_T3), "B syllable overlap with Thread 3"
assert len(A_NEW) == len(set(A_NEW)) and len(B_NEW) == len(set(B_NEW))
assert len(A_NEW) * len(B_NEW) >= 1100

# Forbidden words: every prior experiment JSONL, stranger calibration/test, and ALL Thread 3 entities
t3_ents = [json.loads(l) for l in open(R / "fast_engram/entities.jsonl")]
t3_names = {e["name"].lower() for e in t3_ents}
t3_words = {w.lower() for e in t3_ents for w in e["name"].split()}
t3_last4 = {e["name"].split()[-1].lower()[-4:] for e in t3_ents}

other_dirs = ("deep_name", "full_loop", "concept_gap", "subtext", "subtext_v2", "fast_engram")
other_text = " ".join(p.read_text(errors="ignore") for d in other_dirs for p in (R / d).rglob("*.jsonl")).lower()
cal = json.load(open(R / "stranger/data/calibration_en.json"))
other_text += " ".join(cal["train_sentences"]).lower() + (R / "stranger/data/test_set.json").read_text().lower()

# Also prevent any word from matching any existing calibration/prior word substring or Thread 3 last-4 suffix
used = set()
def fresh_word():
    for _ in range(50000):
        w = r.choice(A_NEW) + r.choice(B_NEW)
        wl = w.lower()
        if wl not in used and wl not in t3_words and wl not in other_text and wl[-4:] not in t3_last4:
            used.add(wl)
            return w
    raise RuntimeError("Exhausted fresh word generator")

def make_name(k):
    prefix = {"author": "the novel ", "director": "the film ", "country": "the town of "}.get(k, "")
    return prefix + (fresh_word() if k == "country" else fresh_word() + " " + fresh_word())

# Fresh split of the 176 (relation, value) pairs:
# dev: 36 values (72 entities), s0: 70 values (140 entities = 7x20 exact), s1: 70 values (140 entities = 7x20 exact)
# Ensure exact counts: 36 + 70 + 70 = 176
all_pairs = []
for k in RELS:
    v = vals[k][:]
    r.shuffle(v)
    n = len(v)
    n_dev = round(n * 0.2)
    rem = n - n_dev
    n_s0 = rem // 2
    for i, o in enumerate(v):
        sp = "dev" if i < n_dev else ("s0" if i < n_dev + n_s0 else "s1")
        all_pairs.append((sp, k, o))

# Balance s0 and s1 to EXACTLY 70 values each (140 entities each = 7 full groups of 20!)
cnt_sp = collections.Counter(sp for sp, _, _ in all_pairs)
while cnt_sp["s1"] > cnt_sp["s0"] + 1:
    idx = next(i for i, (sp, k, _) in enumerate(all_pairs) if sp == "s1")
    _, k, o = all_pairs[idx]
    all_pairs[idx] = ("s0", k, o)
    cnt_sp["s1"] -= 1; cnt_sp["s0"] += 1
if cnt_sp["s0"] == 69 and cnt_sp["s1"] == 71:
    idx = next(i for i, (sp, k, _) in enumerate(all_pairs) if sp == "s1" and k == "country")
    _, k, o = all_pairs[idx]
    all_pairs[idx] = ("s0", k, o)
    cnt_sp["s1"] -= 1; cnt_sp["s0"] += 1
elif cnt_sp["s0"] == 71 and cnt_sp["s1"] == 69:
    idx = next(i for i, (sp, k, _) in enumerate(all_pairs) if sp == "s0" and k == "country")
    _, k, o = all_pairs[idx]
    all_pairs[idx] = ("s1", k, o)
    cnt_sp["s0"] -= 1; cnt_sp["s1"] += 1
assert cnt_sp["dev"] == 36 and cnt_sp["s0"] == 70 and cnt_sp["s1"] == 70, cnt_sp

E_ = []
for sp, k, o in all_pairs:
    for _ in range(2):
        E_.append(dict(name=make_name(k), relation=k, object=o, aliases=al[k, o],
                       split=sp, cluster=f"{k}|{o}", n_donors=cnt[k, o]))
r.shuffle(E_)
for sp in ("dev", "s0", "s1"):
    S = [e for e in E_ if e["split"] == sp]
    for i, e in enumerate(S):
        e["id"] = f"{sp}-{i:03d}"
    for i, e in enumerate(S):
        c = [x for x in S if x["relation"] == e["relation"] and not {n1(g) for g in golds(x)} & {n1(g) for g in golds(e)}]
        e["wrong_id"] = r.choice(c)["id"]

# Background synthetic name pool (bg_entities.jsonl): 120 disjoint names (20 per relation)
# Zero target values, zero donors, zero overlap with dev/s0/s1 or Thread 3!
BG = []
for k in RELS:
    for j in range(20):
        BG.append(dict(id=f"bg-{len(BG):03d}", name=make_name(k), relation=k))

# Fresh real collateral facts: Phi-known, never donors, AND strictly disjoint from Thread 3's real_facts.jsonl!
t3_real = {json.loads(l)["fact_id"] for l in open(R / "fast_engram/real_facts.jsonl")}
t3_real_sub = {n1(json.loads(l)["subject"]) for l in open(R / "fast_engram/real_facts.jsonl")}
dsub = {n1(f["subject"]) for f in donors}
real = []
for sp, src in (("dev", "validation"), ("test", "test")):
    P = [f for f in facts if f["split"] == src and f["phi"]
         and n1(f["subject"]) not in dsub
         and f["fact_id"] not in t3_real
         and n1(f["subject"]) not in t3_real_sub]
    seen = set()
    by = collections.defaultdict(list)
    r.shuffle(P)
    for f in P:
        ns = n1(f["subject"])
        if ns not in seen:
            seen.add(ns)
            by[f["relation"]].append(f)
    out = []
    while len(out) < 100:
        progressed = False
        for k in sorted(by):
            if by[k] and len(out) < 100:
                out.append(by[k].pop())
                progressed = True
        if not progressed:
            raise RuntimeError(f"Not enough fresh real facts for {sp}: got {len(out)}")
    real += [dict(id=f"real-{sp}-{i:03d}", split=sp, **{k: f[k] for k in ("fact_id", "subject", "relation", "object", "aliases")})
             for i, f in enumerate(out)]

# Write files
w = lambda n, X: (H / n).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in X) + "\n")
w("entities.jsonl", E_)
w("bg_entities.jsonl", BG)
w("real_facts.jsonl", real)
w("donors.jsonl", [{k: f[k] for k in ("fact_id", "subject", "relation", "object", "aliases")} for f in donors if cnt[f["relation"], f["object"]] >= 1])

# Strict disjointness proofs
mc_names = {e["name"].lower() for e in E_} | {b["name"].lower() for b in BG}
assert not (mc_names & t3_names), "Full name overlap with Thread 3"
mc_all_words = [e["name"].split()[-1].lower() for e in E_] + [b["name"].split()[-1].lower() for b in BG]
assert len(mc_all_words) == len(set(mc_all_words)), "Last word reused within memory_cartridge"
assert not (set(mc_all_words) & t3_words), "Word overlap with Thread 3"
mc_last4 = {w[-4:] for w in mc_all_words}
assert not (mc_last4 & t3_last4), "Last-4 suffix overlap with Thread 3"
assert all(e["name"].isascii() for e in E_) and all(b["name"].isascii() for b in BG)
vs = {sp: {e["cluster"] for e in E_ if e["split"] == sp} for sp in ("dev", "s0", "s1")}
assert not (vs["dev"] & vs["s0"] or vs["dev"] & vs["s1"] or vs["s0"] & vs["s1"])
for k in RELS:
    for i, a in enumerate(vals[k]):
        for b in vals[k][i + 1:]:
            assert not gs(k, a) & gs(k, b), (a, b)
assert not ({f["fact_id"] for f in real} & t3_real), "Real fact ID overlap with Thread 3"

obj = {sp: {n1(e["object"]) for e in E_ if e["split"] == sp} for sp in vs}
allg = list(dict.fromkeys(g for e in E_ for g in golds(e)))
n_cal_kept = sum(not hit(c.replace("\n", " "), allg) for c in cal["train_sentences"])

lock = {
    "seed": SEED,
    "dev_sha256": sha([e["id"] + "|" + e["name"] + "|" + e["object"] for e in E_ if e["split"] == "dev"]),
    "s0_sha256": sha([e["id"] + "|" + e["name"] + "|" + e["object"] for e in E_ if e["split"] == "s0"]),
    "s1_sha256": sha([e["id"] + "|" + e["name"] + "|" + e["object"] for e in E_ if e["split"] == "s1"]),
    "bg_sha256": sha([b["id"] + "|" + b["name"] + "|" + b["relation"] for b in BG]),
    "real_dev_sha256": sha([f["id"] + "|" + f["subject"] + "|" + f["object"] for f in real if f["split"] == "dev"]),
    "real_test_sha256": sha([f["id"] + "|" + f["subject"] + "|" + f["object"] for f in real if f["split"] == "test"]),
    "donors_sha256": sha([f'{f["fact_id"]}|{f["subject"]}|{f["object"]}' for f in donors]),
    "counts": {
        **{sp: dict(
            entities=sum(e["split"] == sp for e in E_),
            values=len({e["cluster"] for e in E_ if e["split"] == sp}),
            by_relation=dict(collections.Counter(e["relation"] for e in E_ if e["split"] == sp)),
        ) for sp in ("dev", "s0", "s1")},
        "bg": dict(entities=len(BG), by_relation=dict(collections.Counter(b["relation"] for b in BG))),
        "real_dev": 100,
        "real_test": 100,
        "donors": len(donors),
        "calibration_kept": n_cal_kept,
    },
    "disjoint_checks": {
        "t3_name_overlap": 0,
        "t3_word_overlap": 0,
        "t3_last4_suffix_overlap": 0,
        "t3_syllable_overlap": 0,
        "t3_real_fact_overlap": 0,
        "within_mc_last_word_dups": 0,
        "cross_split_cluster_overlap": 0,
        "note_donor_pool": "Same 176 (relation, object) train-split donor values as Thread 3 (>=2 donors known to both models); freshly re-split with seed 20261226.",
    },
    "objects_shared_across_splits_rel_agnostic": {f"{a}/{b}": sorted(obj[a] & obj[b]) for a, b in itertools.combinations(obj, 2)},
}
(H / "splits.json").write_text(json.dumps(lock, indent=1) + "\n")
print(json.dumps(lock, indent=1))
print("real_test relations:", dict(collections.Counter(f["relation"] for f in real if f["split"] == "test")))
print("sample entities:", E_[:4])
print("sample bg:", BG[:3])
