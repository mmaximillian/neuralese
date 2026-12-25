"""CPU-only data preparation and split freezing for Thread 2 (experiments/comm_subspace/).

Builds and freezes:
  - splits_2a.json     : Part 2A-i fresh real-fact splits (map_pool / val / test) + smoke subset from map_pool only
  - binding_items.json : Part 2A-ii brand-new invented-name two-fact binding items (val_bind / test_bind / smoke_bind)
  - items_2b.json      : Part 2B Bayesian evidence-fusion items (train / val / test) + exact generative posteriors
  - splits_meta.json   : All SHA-256 hashes, counts, exclusion checks, token-count audits, and Part 2B ideal-observer table

Zero GPU usage. Zero edits outside experiments/comm_subspace/.
"""
import collections
import glob
import hashlib
import itertools
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
_orig_argv = list(sys.argv)
sys.argv = ["x"]
sys.path.insert(0, str(EXP / "deep_name"))
import step0 as s  # reuse Exp D's exact norm() and hit() unchanged (A6)
sys.argv = _orig_argv

LETTERS = "ABCDEFGH"
CORE_RELS = [
    "author",
    "director",
    "country",
    "citizenship",
    "place of birth",
    "birth year",
    "founding year",
]
REL_FMT = {
    "author": "the novel {}",
    "director": "the film {}",
    "country": "{}",
    "citizenship": "{}",
    "place of birth": "{}",
    "birth year": "{}",
    "founding year": "{}",
}
WORD_RELS = ["author", "director", "country", "citizenship", "place of birth"]
YEAR_RELS = ["birth year", "founding year"]


def sha256_lines(items):
    return hashlib.sha256("\n".join(sorted(items)).encode("utf-8")).hexdigest()


def title_norm(x):
    return s.norm(re.sub(r"^(the )?(novel|film|book|movie|city|country|town) ", "", x.strip(), flags=re.I))


def collect_exclusions(facts):
    """Collect every previously scored real subject AND every previously used made-up name (A5)."""
    scored_exact = set()
    all_used_norms = set()
    all_used_titles = set()
    jsonl_files = sorted(
        p
        for p in glob.glob(str(EXP / "deep_name/**/*.jsonl"), recursive=True)
        + glob.glob(str(EXP / "full_loop/**/*.jsonl"), recursive=True)
        if "/data/" not in p and "smoke" not in p
    )
    for p in jsonl_files:
        for line in open(p):
            r = json.loads(line)
            for k in ("subject", "donor", "recipient", "name", "made_up"):
                val = r.get(k)
                if val:
                    scored_exact.add(val)
                    all_used_norms.add(s.norm(val))
                    all_used_titles.add(title_norm(val))
            # A5: binding_raw.jsonl has no `name` field; parse Fact:/Dato: target names from `msg`
            msg = r.get("msg")
            if msg:
                m = re.search(r"(?:Fact|Dato):\s*(.+)$", msg)
                if m:
                    nm = m.group(1).strip()
                    all_used_norms.add(s.norm(nm))
                    all_used_titles.add(title_norm(nm))
                # Also extract any quoted/entity phrases inside Fact sentences just in case
                for part in re.findall(r"(?:the novel|the film)\s+([A-Z][A-Za-z0-9' -]+?)(?:\s+was|\s+is|\s+came)", msg):
                    all_used_norms.add(s.norm(part))
                    all_used_titles.add(title_norm(part))
            # A5: also include every subject from made_up splits
            if r.get("split", "").startswith("made_up") and r.get("subject"):
                all_used_norms.add(s.norm(r["subject"]))
                all_used_titles.add(title_norm(r["subject"]))

    for f in facts:
        all_used_norms.add(s.norm(f["subject"]))
        all_used_titles.add(title_norm(f["subject"]))
    for line in open(EXP / "concept_gap/entities.jsonl"):
        nm = json.loads(line)["name"]
        all_used_norms.add(s.norm(re.sub(r"\(.*?\)", "", nm)))
        all_used_titles.add(title_norm(re.sub(r"\(.*?\)", "", nm)))

    return jsonl_files, scored_exact, all_used_norms, all_used_titles


def build_2a_splits():
    facts_raw = [json.loads(l) for l in open(EXP / "deep_name/data/facts.jsonl")]
    ours = {s.norm(re.sub(r"\(.*?\)", "", json.loads(l)["name"])) for l in open(EXP / "concept_gap/entities.jsonl")}
    facts = [f for f in facts_raw if s.norm(re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]
    D = np.load(EXP / f"deep_name/cache/Qwen3-4B-Instruct-2507_{len(facts)}.npz")["txt"].tolist()
    q_ok = [bool(s.hit(a, f)) for a, f in zip(D, facts)]

    jsonl_files, scored_exact, all_used_norms, all_used_titles = collect_exclusions(facts)

    # Fresh pool: orig train, Qwen-right, subject in NO prior scored raw file
    fresh_idx = [i for i, f in enumerate(facts) if q_ok[i] and f["split"] == "train" and f["subject"] not in scored_exact]
    fresh_subj = {facts[i]["subject"] for i in fresh_idx}
    fresh_norms = {s.norm(x) for x in fresh_subj}
    fresh_titles = {title_norm(x) for x in fresh_subj}

    # A5: drop map_pool title twins AND map_pool facts whose object/alias matches any fresh subject
    twin_idx = [i for i, f in enumerate(facts) if f["subject"] not in fresh_subj and title_norm(f["subject"]) in fresh_titles]
    obj_hit_idx = [
        i
        for i, f in enumerate(facts)
        if f["subject"] not in fresh_subj and any(s.norm(o) in fresh_norms for o in [f["object"], *f["aliases"]])
    ]
    drop_from_map = set(twin_idx) | set(obj_hit_idx)
    map_pool = [i for i, f in enumerate(facts) if f["subject"] not in fresh_subj and i not in drop_from_map]

    # Split fresh subjects 30% val / 70% test, stratified by first relation (seed 20261223)
    first_rel = {}
    for i in fresh_idx:
        first_rel.setdefault(facts[i]["subject"], facts[i]["relation"])
    rng = random.Random(20261223)
    val_subj, test_subj = set(), set()
    for rel in sorted(set(first_rel.values())):
        L = sorted(k for k, v in first_rel.items() if v == rel)
        rng.shuffle(L)
        nv = round(0.30 * len(L))
        val_subj |= set(L[:nv])
        test_subj |= set(L[nv:])
    assert not (val_subj & test_subj)
    assert val_subj | test_subj == fresh_subj

    val_idx = [i for i in fresh_idx if facts[i]["subject"] in val_subj]
    test_idx = [i for i in fresh_idx if facts[i]["subject"] in test_subj]

    # Strict disjointness assertions
    map_subj = {facts[i]["subject"] for i in map_pool}
    map_titles = {title_norm(x) for x in map_subj}
    assert not (map_subj & (val_subj | test_subj))
    assert not (map_titles & fresh_titles)
    for i in map_pool:
        assert not any(s.norm(o) in fresh_norms for o in [facts[i]["object"], *facts[i]["aliases"]])

    # Smoke split from map_pool ONLY (never touches val or test)
    smoke_rng = random.Random(9001)
    mp_subj = sorted(map_subj)
    smoke_rng.shuffle(mp_subj)
    sm_fit_s = set(mp_subj[:180])
    sm_val_s = set(mp_subj[180:230])
    sm_test_s = set(mp_subj[230:280])
    smoke_fit = [i for i in map_pool if facts[i]["subject"] in sm_fit_s]
    smoke_val = [i for i in map_pool if facts[i]["subject"] in sm_val_s and q_ok[i]]
    smoke_test = [i for i in map_pool if facts[i]["subject"] in sm_test_s and q_ok[i]]

    out = dict(
        seed=20261223,
        map_pool=map_pool,
        val=val_idx,
        test=test_idx,
        smoke_fit=smoke_fit,
        smoke_val=smoke_val,
        smoke_test=smoke_test,
        dropped_twin_count=len(twin_idx),
        dropped_obj_hit_count=len(obj_hit_idx),
        val_hash=sha256_lines(val_subj),
        test_hash=sha256_lines(test_subj),
        n_facts_filtered=len(facts),
        n_map_pool_subjects=len(map_subj),
        n_val_subjects=len(val_subj),
        n_test_subjects=len(test_subj),
        val_years=sum(facts[i]["object"].isdigit() for i in val_idx),
        val_words=sum(not facts[i]["object"].isdigit() for i in val_idx),
        test_years=sum(facts[i]["object"].isdigit() for i in test_idx),
        test_words=sum(not facts[i]["object"].isdigit() for i in test_idx),
    )
    json.dump(out, open(HERE / "splits_2a.json", "w"))
    return facts, map_pool, out, jsonl_files, all_used_norms, all_used_titles


def build_binding_items(facts, map_pool, all_used_norms, all_used_titles):
    """Build Part 2A-ii two-fact binding items with BRAND-NEW made-up names (each used ONCE, A6)."""
    # Syllables completely fresh & disjoint from prior seed 11/77 generator where checked by exclusion set
    S1 = "Bram Cael Dori Fael Gorn Hald Iven Kald Lorn Mael Neld Oren Pael Qorn Rael Sorn Tald Uven Vael Worn Xald Yoren Zael".split()
    S2 = "adar evel idor omak ulan yren aster ebok ilon umar alen eron".split()
    S3 = "Beacon Pier Gorge Spire Bridge Bastion Terrace Wharf Citadel Archway Meadow Cairn".split()

    rng = random.Random(20261224)  # NOT 11 or 77
    vals_by_rel = {k: [f for f in facts if f["relation"] == k] for k in CORE_RELS}
    top_vals = {
        k: [v for v, _ in collections.Counter(f["object"] for f in vals_by_rel[k]).most_common(40)]
        for k in CORE_RELS
    }
    aliases = {(k, f["object"]): f["aliases"] for k in CORE_RELS for f in vals_by_rel[k]}

    used_new_norms = set()
    used_new_titles = set()

    def fresh_name(rel):
        while True:
            w1 = rng.choice(S1) + rng.choice(S2)
            if rel in ("author", "director", "country", "founding year"):
                base = f"{w1} {rng.choice(S3)}"
            else:
                base = f"{w1} {rng.choice(S1)}{rng.choice(S2)}"
            nm = REL_FMT[rel].format(base)
            nn = s.norm(nm)
            tn = title_norm(nm)
            if nn in all_used_norms or tn in all_used_titles:
                continue
            if nn in used_new_norms or tn in used_new_titles:
                continue
            if s.norm(base) in all_used_norms or s.norm(base) in used_new_norms:
                continue
            used_new_norms.add(nn)
            used_new_titles.add(tn)
            used_new_norms.add(s.norm(base))
            return nm

    def make_split(n_total, split_name):
        assert n_total % 4 == 0
        # Exact 50/50 word vs year, exact 50/50 asked_first vs asked_second
        items = []
        for idx in range(n_total):
            is_year = (idx % 2 == 1)
            asked_first = ((idx // 2) % 2 == 0)
            rel = YEAR_RELS[(idx // 4) % len(YEAR_RELS)] if is_year else WORD_RELS[(idx // 4) % len(WORD_RELS)]
            va, vb = rng.sample(top_vals[rel], 2)
            na = fresh_name(rel)
            nb = fresh_name(rel)
            items.append(
                dict(
                    item_id=f"{split_name}_{idx:04d}",
                    cluster_id=f"{split_name}_{idx:04d}",
                    split=split_name,
                    relation=rel,
                    is_year=is_year,
                    asked_first=asked_first,
                    name_a=na,
                    object_a=va,
                    aliases_a=aliases[(rel, va)],
                    name_b=nb,
                    object_b=vb,
                    aliases_b=aliases[(rel, vb)],
                )
            )
        return items

    val_bind = make_split(120, "val_bind")
    test_bind = make_split(240, "test_bind")
    smoke_bind = make_split(24, "smoke_bind")

    # Verify every invented name is used exactly once across val+test+smoke
    all_names = [it[k] for it in val_bind + test_bind + smoke_bind for k in ("name_a", "name_b")]
    assert len(all_names) == len(set(all_names))

    # Build unseen_values mask on map_pool: remove any fact whose object/alias matches any val_bind/test_bind value
    used_bind_vals = {
        s.norm(x)
        for it in val_bind + test_bind
        for x in [it["object_a"], *it["aliases_a"], it["object_b"], *it["aliases_b"]]
    }
    unseen_map_pool = [
        i
        for i in map_pool
        if not (used_bind_vals & {s.norm(x) for x in [facts[i]["object"], *facts[i]["aliases"]]})
    ]

    # Pre-build deterministic two_fact pairings from map_pool (for BOTH all_values and unseen_values)
    def pair_facts(pool_indices, seed):
        rp = random.Random(seed)
        by_rel = collections.defaultdict(list)
        for i in pool_indices:
            by_rel[facts[i]["relation"]].append(i)
        pairs = []
        used_idx = set()
        for rel in sorted(by_rel):
            L = list(by_rel[rel])
            rp.shuffle(L)
            # Pair items with distinct subjects AND distinct normalized objects
            for i in L:
                if i in used_idx:
                    continue
                oi = s.norm(facts[i]["object"])
                si = facts[i]["subject"]
                for j in L:
                    if j == i or j in used_idx:
                        continue
                    if facts[j]["subject"] != si and s.norm(facts[j]["object"]) != oi:
                        first = (len(pairs) % 2 == 0)
                        pairs.append((i, j, first))
                        used_idx.add(i)
                        used_idx.add(j)
                        break
        rp.shuffle(pairs)
        return pairs

    two_pairs_all = pair_facts(map_pool, 202612241)
    two_pairs_unseen = pair_facts(unseen_map_pool, 202612242)

    out = dict(
        seed=20261224,
        val_bind=val_bind,
        test_bind=test_bind,
        smoke_bind=smoke_bind,
        unseen_map_pool=unseen_map_pool,
        two_pairs_all=two_pairs_all,
        two_pairs_unseen=two_pairs_unseen,
        val_bind_hash=sha256_lines(it["name_a"] for it in val_bind),
        test_bind_hash=sha256_lines(it["name_a"] for it in test_bind),
        n_excluded_used_norms=len(all_used_norms),
        n_unseen_map_pool=len(unseen_map_pool),
        n_two_pairs_all=len(two_pairs_all),
        n_two_pairs_unseen=len(two_pairs_unseen),
        n_unique_invented_names=len(all_names),
    )
    json.dump(out, open(HERE / "binding_items.json", "w"))
    return out


# ---------------- Part 2B: Exact Bayesian Evidence Fusion (Gaussian Log-Likelihoods) ----------------

MU_2B = 0.8
SIG_2B = 1.0


def softmax_np(logits):
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def kl_div(p, q, eps=1e-12):
    p = np.asarray(p, dtype=np.float64)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    q = q / q.sum()
    p = p / p.sum()
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def format_text_codes(p):
    """Build ALL <=k-token text formats strictly from probability vector p (same source for all arms, B7)."""
    order = np.argsort(-p, kind="stable")
    letters_ranked = [LETTERS[i] for i in order]
    t1_top1 = " " + letters_ranked[0]
    t1_top2_pair = letters_ranked[0] + letters_ranked[1]
    t4_top4_ranked = " " + " ".join(letters_ranked[:4])
    t4_full_rank = "".join(letters_ranked)

    # 8 quantized tenths digits 0..9 (rounded, clamped)
    digs = np.clip(np.round(p * 9.0).astype(int), 0, 9)
    t4_packed_8 = "".join(str(int(d)) for d in digs)
    # C6: 8 digits scaled so top cause = 9 (uses full 0..9 dynamic range for relative ratios!)
    pmax = max(float(p.max()), 1e-12)
    digs_rel = np.clip(np.round((p / pmax) * 9.0).astype(int), 0, 9)
    t4_packed_8_rel = "".join(str(int(d)) for d in digs_rel)
    # Pair + 8 digits (4 tokens exact in Phi-4)
    t4_pair_8dig = letters_ranked[0] + letters_ranked[1] + t4_packed_8
    # 12 digits: top-4 (option index 0..7 with 0=A..7=H, 2-digit pct 00..99)
    top4_pct = [min(99, int(round(100.0 * p[i]))) for i in order[:4]]
    t4_packed_12 = "".join(f"{int(order[j])}{top4_pct[j]:02d}" for j in range(4))

    # Compact semi-natural formats
    p1 = min(99, int(round(100.0 * p[order[0]])))
    p2 = min(99, int(round(100.0 * p[order[1]])))
    t4_top2_pct = f" {letters_ranked[0]}{p1:02d} {letters_ranked[1]}{p2:02d}"
    # C6: no-space top-2 percentages ("B32D21", 4 tokens exact in Phi-4)
    t4_top2_pct_nospace = f"{letters_ranked[0]}{p1:02d}{letters_ranked[1]}{p2:02d}"

    def tier(prob):
        if prob >= 0.30:
            return "high"
        if prob >= 0.15:
            return "med"
        return "low"

    t4_top2_tier = f" {letters_ranked[0]} {tier(p[order[0]])} {letters_ranked[1]} {tier(p[order[1]])}"
    # Uncapped full-posterior ceiling
    full_text_probs = " ".join(f"{LETTERS[i]}:{p[i]:.2f}" for i in range(8))

    return dict(
        t1_top1=t1_top1,
        t1_top2_pair=t1_top2_pair,
        t4_top4_ranked=t4_top4_ranked,
        t4_full_rank=t4_full_rank,
        t4_packed_8=t4_packed_8,
        t4_packed_8_rel=t4_packed_8_rel,
        t4_pair_8dig=t4_pair_8dig,
        t4_packed_12=t4_packed_12,
        t4_top2_pct=t4_top2_pct,
        t4_top2_pct_nospace=t4_top2_pct_nospace,
        t4_top2_tier=t4_top2_tier,
        full_text_probs=full_text_probs,
    )


def ideal_observer_summary(items, train_items):
    """Exact/near-exact ideal observer given E_2 plus what each compact format reveals about E_1 (B6)."""
    # Compute mean order-statistic probabilities from train_items (label-symmetric, zero test peeking)
    p_tr = np.stack([it["p_a"] for it in train_items])
    ord_tr = np.argsort(-p_tr, axis=1)
    mean_sorted = np.take_along_axis(p_tr, ord_tr, axis=1).mean(0)  # length 8, sums to 1

    # Helper: reconstruct Bayes-optimal mean E[p_A | top-m ranking]
    def p_from_rank(pa, m):
        o = np.argsort(-pa, kind="stable")
        est = np.zeros(8, dtype=np.float64)
        for j in range(m):
            est[o[j]] = mean_sorted[j]
        if m < 8:
            rem = mean_sorted[m:].sum() / (8 - m)
            for j in range(m, 8):
                est[o[j]] = rem
        return est

    # For tier codes, compute train mean probability per tier
    tier_bins = {0: [], 1: [], 2: []}
    for it in train_items:
        for pr in it["p_a"]:
            t = 2 if pr >= 0.30 else (1 if pr >= 0.15 else 0)
            tier_bins[t].append(pr)
    tier_mean = {t: float(np.mean(v)) if v else 0.05 for t, v in tier_bins.items()}

    # For digit codes, decode the literal message directly
    def decode_msg(arm, msg, pa_src):
        if arm == "t1_top1":
            return p_from_rank(pa_src, 1)
        if arm == "t1_top2_pair":
            return p_from_rank(pa_src, 2)
        if arm == "t4_top4_ranked":
            return p_from_rank(pa_src, 4)
        if arm == "t4_full_rank":
            # msg length may be 6..8 letters after 4-tok truncation
            m = len(msg)
            return p_from_rank(pa_src, m)
        if arm == "t4_packed_8":
            # 8 digits 0..9 -> add 0.25 smoothing floor for zeros
            d = np.array([int(ch) for ch in msg], dtype=np.float64)
            est = np.clip(d / 9.0, 0.02, 1.0)
            return est / est.sum()
        if arm == "t4_packed_8_rel":
            d = np.array([int(ch) for ch in msg], dtype=np.float64)
            est = np.clip(d / 9.0, 0.03, 1.0)
            return est / est.sum()
        if arm == "t4_pair_8dig":
            d = np.array([int(ch) for ch in msg[2:]], dtype=np.float64)
            est = np.clip(d / 9.0, 0.02, 1.0)
            return est / est.sum()
        if arm == "t4_packed_12":
            # 4 x (idx, 2-digit pct)
            est = np.zeros(8, dtype=np.float64)
            used = []
            for j in range(4):
                idx = int(msg[3 * j])
                pct = int(msg[3 * j + 1 : 3 * j + 3]) / 100.0
                est[idx] = max(pct, 0.005)
                used.append(idx)
            rem = max(0.01, 1.0 - est[used].sum())
            for i in range(8):
                if i not in used:
                    est[i] = rem / 4.0
            return est / est.sum()
        if arm == "t4_top2_pct":
            toks = msg.strip().split()
            i1, p1 = LETTERS.index(toks[0][0]), int(toks[0][1:]) / 100.0
            i2, p2 = LETTERS.index(toks[1][0]), int(toks[1][1:]) / 100.0
            est = np.full(8, max(0.01, 1.0 - p1 - p2) / 6.0)
            est[i1], est[i2] = max(p1, 0.005), max(p2, 0.005)
            return est / est.sum()
        if arm == "t4_top2_pct_nospace":
            i1, p1 = LETTERS.index(msg[0]), int(msg[1:3]) / 100.0
            i2, p2 = LETTERS.index(msg[3]), int(msg[4:6]) / 100.0
            est = np.full(8, max(0.01, 1.0 - p1 - p2) / 6.0)
            est[i1], est[i2] = max(p1, 0.005), max(p2, 0.005)
            return est / est.sum()
        if arm == "t4_top2_tier":
            toks = msg.strip().split()
            tmap = {"high": 2, "med": 1, "low": 0}
            i1, p1 = LETTERS.index(toks[0]), tier_mean[tmap[toks[1]]]
            i2, p2 = LETTERS.index(toks[2]), tier_mean[tmap[toks[3]]]
            est = np.full(8, max(0.01, 1.0 - p1 - p2) / 6.0)
            est[i1], est[i2] = p1, p2
            return est / est.sum()
        raise ValueError(arm)

    res = {}
    arms = [
        "no_msg",
        "t1_top1",
        "t1_top2_pair",
        "t4_top4_ranked",
        "t4_full_rank",
        "t4_packed_8",
        "t4_packed_8_rel",
        "t4_pair_8dig",
        "t4_packed_12",
        "t4_top2_pct",
        "t4_top2_pct_nospace",
        "t4_top2_tier",
        "full_text_probs",
    ]
    for arm in arms:
        accs, kls, ru_accs = [], [], []
        for it in items:
            pa = np.array(it["p_a"])
            pb = np.array(it["p_b"])
            pj = np.array(it["p_joint"])
            h_star = it["h_star"]
            if arm == "no_msg":
                q = pb
            elif arm == "full_text_probs":
                q = pj
            else:
                est_a = decode_msg(arm, it["oracle_codes"][arm], pa)
                q = est_a * pb
                q = q / q.sum()
            accs.append(float(np.argmax(q) == h_star))
            kls.append(kl_div(pj, q))
            if it["runner_up_decisive"]:
                ru_accs.append(float(np.argmax(q) == h_star))
        res[arm] = dict(
            acc=round(float(np.mean(accs)), 4),
            kl=round(float(np.mean(kls)), 4),
            runner_up_acc=round(float(np.mean(ru_accs)), 4),
        )
    return res


def build_2b_items():
    """Build exact Part 2B Bayesian evidence-fusion items (B1, B2, B6, B10)."""
    tk = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct", local_files_only=True)
    # Verify ALL 56 ordered pairs in context
    pfx = "Partner message:\n"
    bp = tk.encode(pfx, add_special_tokens=False)
    for a, b in itertools.permutations(LETTERS, 2):
        ids = tk.encode(pfx + a + b, add_special_tokens=False)
        assert len(ids) - len(bp) == 1, f"Pair {a+b} not 1 token!"

    np_rng = np.random.default_rng(20261225)
    py_rng = random.Random(20261225)

    # Exact balanced h* across A..H per split; unique argmax in p_A, p_B, and p_joint (tie-free!)
    def gen_split(n_total, split_name):
        assert n_total % 8 == 0
        per_h = n_total // 8
        buckets = {h: [] for h in range(8)}
        while any(len(buckets[h]) < per_h for h in range(8)):
            y_true = int(np_rng.integers(0, 8))
            la = SIG_2B * np_rng.normal(size=8)
            lb = SIG_2B * np_rng.normal(size=8)
            la[y_true] += MU_2B
            lb[y_true] += MU_2B
            # Round to 1 decimal place so exact scores shown in text equal exact scores in Bayes formula!
            la = np.round(la, 1)
            lb = np.round(lb, 1)
            lt = np.round(la + lb, 1)
            # Deterministic tie-free filter (zero model peeking)
            if (la == la.max()).sum() != 1 or (lb == lb.max()).sum() != 1 or (lt == lt.max()).sum() != 1:
                continue
            h_star = int(np.argmax(lt))
            if len(buckets[h_star]) >= per_h:
                continue
            sc = MU_2B / (SIG_2B ** 2)
            pa = softmax_np(sc * la)
            pb = softmax_np(sc * lb)
            pj = softmax_np(sc * lt)
            am_a = int(np.argmax(pa))
            am_b = int(np.argmax(pb))
            ru_dec = (h_star != am_a) and (h_star != am_b)
            buckets[h_star].append(
                dict(
                    y_true=y_true,
                    h_star=h_star,
                    ll_a=la.tolist(),
                    ll_b=lb.tolist(),
                    p_a=pa.tolist(),
                    p_b=pb.tolist(),
                    p_joint=pj.tolist(),
                    top1_a=am_a,
                    top1_b=am_b,
                    top1_a_prob=float(pa.max()),
                    entropy_a_bits=float(-np.sum(pa * np.log2(np.clip(pa, 1e-12, 1.0)))),
                    runner_up_decisive=bool(ru_dec),
                    oracle_codes=format_text_codes(pa),
                )
            )
        items = []
        for h in range(8):
            items.extend(buckets[h])
        py_rng.shuffle(items)
        for idx, it in enumerate(items):
            it["item_id"] = f"{split_name}_{idx:04d}"
            it["cluster_id"] = it["item_id"]  # one independent base case per item
            it["split"] = split_name
        return items

    train = gen_split(400, "train")
    val = gen_split(240, "val")
    test = gen_split(800, "test")

    # Verify B10: runner_up_decisive >= 100 in test
    ru_test = sum(it["runner_up_decisive"] for it in test)
    ru_val = sum(it["runner_up_decisive"] for it in val)
    ru_train = sum(it["runner_up_decisive"] for it in train)
    assert ru_test >= 100, f"runner_up_decisive in test too small: {ru_test}"

    # Verify B2: exact token counts in prompt context for ALL items
    tok_max = collections.defaultdict(int)
    n_full_rank_trunc = 0
    for it in train + val + test:
        cd = it["oracle_codes"]
        fr = cd["t4_full_rank"]
        while len(tk.encode(pfx + fr, add_special_tokens=False)) - len(bp) > 4:
            fr = fr[:-1]
        if fr != cd["t4_full_rank"]:
            n_full_rank_trunc += 1
            cd["t4_full_rank"] = fr
        for k in ("t1_top1", "t1_top2_pair"):
            ids = tk.encode(pfx + cd[k], add_special_tokens=False)
            dt = len(ids) - len(bp)
            tok_max[k] = max(tok_max[k], dt)
            assert dt <= 1, f"{k} exceeded 1 tok: {cd[k]!r} -> {dt}"
        for k in ("t4_top4_ranked", "t4_full_rank", "t4_packed_8", "t4_packed_8_rel", "t4_pair_8dig", "t4_packed_12", "t4_top2_pct", "t4_top2_pct_nospace", "t4_top2_tier"):
            ids = tk.encode(pfx + cd[k], add_special_tokens=False)
            dt = len(ids) - len(bp)
            tok_max[k] = max(tok_max[k], dt)
            assert dt <= 4, f"{k} exceeded 4 tok: {cd[k]!r} -> {dt}"

    io_test = ideal_observer_summary(test, train)
    out = dict(
        seed=20261225,
        generator="gaussian_log_likelihood_1dec",
        mu=MU_2B,
        sigma=SIG_2B,
        train=train,
        val=val,
        test=test,
        train_hash=sha256_lines(it["item_id"] for it in train),
        val_hash=sha256_lines(it["item_id"] for it in val),
        test_hash=sha256_lines(it["item_id"] for it in test),
        h_star_counts_test=dict(sorted(collections.Counter(LETTERS[it["h_star"]] for it in test).items())),
        top1_a_counts_test=dict(sorted(collections.Counter(LETTERS[it["top1_a"]] for it in test).items())),
        runner_up_decisive_counts=dict(train=ru_train, val=ru_val, test=ru_test),
        mean_top1_a_prob_test=round(float(np.mean([it["top1_a_prob"] for it in test])), 4),
        mean_entropy_a_bits_test=round(float(np.mean([it["entropy_a_bits"] for it in test])), 4),
        token_count_max_in_context=dict(tok_max),
        n_full_rank_truncated_to_fit_4tok=n_full_rank_trunc,
        ideal_observer_test=io_test,
    )
    json.dump(out, open(HERE / "items_2b.json", "w"))
    return out


def main():
    facts, map_pool, sp2a, jsonl_files, used_norms, used_titles = build_2a_splits()
    bind = build_binding_items(facts, map_pool, used_norms, used_titles)
    i2b = build_2b_items()

    meta = dict(
        prior_jsonl_files_excluded=jsonl_files,
        part_2a_i={k: v for k, v in sp2a.items() if not isinstance(v, list)},
        part_2a_ii={
            k: v
            for k, v in bind.items()
            if not isinstance(v, list)
        },
        part_2b={
            k: v
            for k, v in i2b.items()
            if k not in ("train", "val", "test")
        },
    )
    meta["part_2a_i"]["n_map_pool"] = len(sp2a["map_pool"])
    meta["part_2a_i"]["n_val"] = len(sp2a["val"])
    meta["part_2a_i"]["n_test"] = len(sp2a["test"])
    meta["part_2a_i"]["n_smoke_fit"] = len(sp2a["smoke_fit"])
    meta["part_2a_i"]["n_smoke_val"] = len(sp2a["smoke_val"])
    meta["part_2a_i"]["n_smoke_test"] = len(sp2a["smoke_test"])
    json.dump(meta, open(HERE / "splits_meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
