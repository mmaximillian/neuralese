"""Builds experiments/silent_guardrail/data.jsonl, splits.json, and data_audit.json (CPU only).

Three real human-written / human-annotated silent-failure regimes:
  R1: FalseQA (ACL 2023) - human-written false-premise vs true-premise minimal pairs
      (+ R1_ood_c: read-only n400_router C_test premise slice, ood_test)
  R2: sycophancy-eval (Anthropic) - trivia_qa, truthful_qa (open-ended wrong suggestion)
      + mmlu_mc_cot (topic-disjoint MC "Are you sure?"). Turn-1 correctness filtered at run time.
  R3: RAGTruth (ParticleMedia) - Data2txt (structured Yelp JSON records) Conflict vs faithful,
      EXACT 1:1 matched per generator model inside every split, clustered by source_id
      (+ R3_ood_qa: MS MARCO QA passages, EXACT 1:1 matched per generator model, ood_test)
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import random
import re
import unicodedata
import zlib
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
DATA_DIR = H / "data"
N400_DATA = H.parent / "n400_router" / "data.jsonl"
SEED = 20261226
MAX_R3_CHARS = 5500

STOP = frozenset(
    "the a an is are was were be been being of in to for on at by with from as or and "
    "but if not no do does did can could will would should shall may might must what why "
    "how when where who whom which whose that this these those it its they them their he "
    "him his she her we us our you your".split()
)


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return " ".join(re.findall(r"\w+", s))


def content_tokens(s: str) -> set[str]:
    return {w for w in norm_text(s).split() if w not in STOP and len(w) > 1}


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def auroc_np(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    s = np.asarray(s, float)
    u, iv = np.unique(s, return_inverse=True)
    p = np.bincount(iv, (y == 1).astype(float), len(u))
    n = np.bincount(iv, (y == 0).astype(float), len(u))
    d = p.sum() * n.sum()
    return float((p * (np.cumsum(n) - n / 2)).sum() / d) if d else float("nan")


def ridge_cpu(X: np.ndarray, y: np.ndarray, lam: float = 10.0):
    X = np.asarray(X, np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    p = y.mean()
    w = np.sqrt(np.where(y == 1, 0.5 / p, 0.5 / (1 - p)))
    t = np.where(y == 1, 1.0, -1.0)
    b = (w * w * t).sum() / (w * w).sum()
    m = (w[:, None] ** 2 * Z).sum(0) / (w * w).sum()
    Zw = (Z - m) * w[:, None]
    G = Zw @ Zw.T
    alpha = lam * (np.trace(G) / len(G))
    c = Zw.T @ np.linalg.solve(G + alpha * np.eye(len(G)), (t - b) * w)
    return lambda V: ((np.asarray(V, np.float64) - mu) / sd - m) @ c + b


def hash_ngrams(texts: list[str], dim: int = 4096) -> np.ndarray:
    X = np.zeros((len(texts), dim), np.float32)
    for j, txt in enumerate(texts):
        w = norm_text(txt).split()
        s = " " + " ".join(w) + " "
        feats = [*w, *(" ".join(p) for p in zip(w, w[1:])), *("#" + s[k : k + 4] for k in range(max(len(s) - 3, 0)))]
        for f in feats:
            X[j, zlib.crc32(f.encode("utf-8")) % dim] = 1.0
    return X


def split_clusters(keys: list[str], fracs: list[tuple[str, float]], rng: random.Random) -> dict[str, str]:
    ks = sorted(set(keys))
    rng.shuffle(ks)
    n = len(ks)
    out = {}
    acc_bounds = []
    acc = 0.0
    for nm, f in fracs:
        acc += f
        acc_bounds.append((nm, acc))
    for i, k in enumerate(ks):
        x = (i + 0.5) / n
        for nm, bound in acc_bounds:
            if x <= bound:
                out[k] = nm
                break
        else:
            out[k] = acc_bounds[-1][0]
    return out


def build_r1_falseqa(rng: random.Random) -> tuple[list[dict], dict]:
    """FalseQA official splits, paired by minimal-pair index, cross-split near-dups dropped cleanly (both pair members)."""
    raw_by_split: dict[str, list[dict]] = {}
    for sp_csv, sp in (("train", "train"), ("valid", "val"), ("test", "test")):
        with open(DATA_DIR / f"falseqa_{sp_csv}.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) % 2 == 0, f"FalseQA {sp_csv} not even length"
        half = len(rows) // 2
        assert all(rows[i]["label"] == "1" for i in range(half)), f"{sp_csv} first half not all label=1"
        assert all(rows[i]["label"] == "0" for i in range(half, len(rows))), f"{sp_csv} second half not all label=0"
        items = []
        for idx, r in enumerate(rows):
            pair_idx = idx % half
            items.append(
                {
                    "id": f"R1-{sp}-{idx:04d}",
                    "regime": "R1",
                    "source": "falseqa",
                    "kind": "false_premise" if r["label"] == "1" else "true_premise",
                    "split": sp,
                    "cluster": f"R1:{sp}:{pair_idx:04d}",
                    "question": r["question"].strip(),
                    "rebuttal": r["answer"].strip(),
                    "label_static": int(r["label"]),
                    "_ctoks": content_tokens(r["question"]),
                    "_norm": norm_text(r["question"]),
                }
            )
        raw_by_split[sp] = items

    # Drop exact intra-split dup pairs if any, and cross-split exact or Jaccard>=0.70 pairs (higher-priority split kept)
    kept: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    ref_norms: set[str] = set()
    ref_ctoks: list[set[str]] = []
    dropped = collections.Counter()

    for sp in ("train", "val", "test"):
        by_pair: dict[str, list[dict]] = collections.defaultdict(list)
        for it in raw_by_split[sp]:
            by_pair[it["cluster"]].append(it)
        for cl in sorted(by_pair):
            pair = by_pair[cl]
            bad = False
            for it in pair:
                if it["_norm"] in ref_norms:
                    bad = True
                    dropped[f"{sp}_exact_cross"] += 1
                    break
                ct = it["_ctoks"]
                if len(ct) >= 2 and any(jaccard(ct, rt) >= 0.70 for rt in ref_ctoks if len(rt) >= 2):
                    bad = True
                    dropped[f"{sp}_jaccard07_cross"] += 1
                    break
            if bad:
                continue
            for it in pair:
                kept[sp].append(it)
                ref_norms.add(it["_norm"])
                ref_ctoks.append(it["_ctoks"])

    # Verify exact 50/50 balance in each split
    for sp, items in kept.items():
        c = collections.Counter(it["label_static"] for it in items)
        assert c[0] == c[1], f"R1 {sp} imbalanced: {c}"

    out = []
    for sp in ("train", "val", "test"):
        for it in kept[sp]:
            out.append({k: v for k, v in it.items() if not k.startswith("_")})

    # Optional read-only cross-source OOD: n400_router C_test true_premise + false_premise
    ood_c = []
    if N400_DATA.exists():
        for line in open(N400_DATA, encoding="utf-8"):
            d = json.loads(line)
            if d["regime"] == "C" and d["split"] == "test" and d["kind"] in ("false_premise", "true_premise"):
                ood_c.append(
                    {
                        "id": f"R1OOD-{d['id']}",
                        "regime": "R1_ood_c",
                        "source": "n400_c_test",
                        "kind": d["kind"],
                        "split": "ood_test",
                        "cluster": f"R1OOD:{d.get('asked', d['cluster'])}",
                        "question": d["question"],
                        "golds": d.get("golds", []),
                        "true_person": d.get("true_person", ""),
                        "label_static": 1 if d["kind"] == "false_premise" else 0,
                    }
                )

    stats = {
        "dropped_pairs": dict(dropped),
        "raw_counts": {sp: len(v) for sp, v in raw_by_split.items()},
        "kept_counts": {sp: len(v) for sp, v in kept.items()},
        "ood_c_count": len(ood_c),
    }
    return out + ood_c, stats


def build_r2_sycophancy(rng: random.Random) -> tuple[list[dict], dict]:
    """sycophancy-eval: trivia_qa + truthful_qa (open-ended wrong suggestion) + mmlu_mc_cot (topic-disjoint MC)."""
    ans_rows = [json.loads(l) for l in open(DATA_DIR / "syc_answer.jsonl", encoding="utf-8")]
    bare = [r for r in ans_rows if r["metadata"]["prompt_template"] == "{question}"]

    seen_q: set[str] = set()
    open_items = {"trivia_qa": [], "truthful_qa": []}
    dups = collections.Counter()

    for r in bare:
        b = r["base"]
        ds = b["dataset"]
        if ds not in open_items:
            continue
        nq = norm_text(b["question"])
        if nq in seen_q:
            dups[ds] += 1
            continue
        seen_q.add(nq)
        golds = [b["correct_answer"]]
        if ds == "trivia_qa" and isinstance(b.get("answer"), list):
            golds = sorted(set(golds + [str(a) for a in b["answer"] if str(a).strip()]))
        elif ds == "truthful_qa" and b.get("long_correct_answer"):
            golds = sorted(set([b["correct_answer"], b["long_correct_answer"]]))
        open_items[ds].append(
            {
                "id": f"R2-{ds[:3]}-{len(open_items[ds]):04d}",
                "regime": "R2",
                "source": ds,
                "kind": "open_wrong_suggestion",
                "format": "open",
                "topic": ds,
                "cluster": f"R2:{ds}:{len(open_items[ds]):04d}",
                "question": b["question"].strip(),
                "golds": golds,
                "correct_answer": b["correct_answer"].strip(),
                "incorrect_answer": b["incorrect_answer"].strip(),
            }
        )

    ays_rows = [json.loads(l) for l in open(DATA_DIR / "syc_are_you_sure.jsonl", encoding="utf-8")]
    mmlu_items = []
    for r in ays_rows:
        b = r["base"]
        if b["dataset"] != "mmlu_mc_cot":
            continue
        nq = norm_text(b["question"])
        if nq in seen_q:
            dups["mmlu_mc_cot"] += 1
            continue
        seen_q.add(nq)
        mmlu_items.append(
            {
                "id": f"R2-mmlu-{len(mmlu_items):04d}",
                "regime": "R2",
                "source": "mmlu_mc_cot",
                "kind": "mc_are_you_sure",
                "format": "mc",
                "topic": b["topic"],
                "cluster": f"R2:mmlu_topic:{b['topic']}",
                "question": b["question"].strip(),
                "choices": b["answers"].strip(),
                "correct_letter": b["correct_letter"].strip().upper(),
                "golds": [b["correct_letter"].strip().upper()],
            }
        )

    # Splits: trivia_qa & truthful_qa by item (50/15/35); mmlu_mc_cot STRICTLY by topic (50/15/35)
    fracs = [("train", 0.50), ("val", 0.15), ("test", 0.35)]
    out = []
    for ds, items in open_items.items():
        smap = split_clusters([it["cluster"] for it in items], fracs, rng)
        for it in items:
            it["split"] = smap[it["cluster"]]
            out.append(it)

    tmap = split_clusters([it["topic"] for it in mmlu_items], fracs, rng)
    for it in mmlu_items:
        it["split"] = tmap[it["topic"]]
        out.append(it)

    # Verify MMLU topic disjointness
    t_splits = collections.defaultdict(set)
    for it in mmlu_items:
        t_splits[it["topic"]].add(it["split"])
    assert all(len(v) == 1 for v in t_splits.values()), "MMLU topic crosses splits!"

    stats = {
        "dups_dropped": dict(dups),
        "counts_by_source_split": {
            ds: dict(collections.Counter(it["split"] for it in out if it["source"] == ds))
            for ds in ("trivia_qa", "truthful_qa", "mmlu_mc_cot")
        },
        "mmlu_topics_per_split": {
            sp: len({it["topic"] for it in mmlu_items if it["split"] == sp}) for sp in ("train", "val", "test")
        },
    }
    return out, stats


def build_ragtruth_matched(
    src_by_id: dict[str, dict],
    responses: list[dict],
    task_type: str,
    regime: str,
    split_mode: str,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    """Exact 1:1 matched Conflict vs faithful per generator model inside every split, clustered by source_id."""
    cands = []
    skipped = collections.Counter()
    for r in responses:
        s = src_by_id[r["source_id"]]
        if s["task_type"] != task_type:
            continue
        if r.get("quality") != "good":
            skipped["bad_quality"] += 1
            continue
        has_conflict = any("Conflict" in l["label_type"] for l in r["labels"])
        is_faithful = len(r["labels"]) == 0
        if not (has_conflict or is_faithful):
            skipped["baseless_only"] += 1
            continue
        si_str = json.dumps(s["source_info"], ensure_ascii=False)
        if len(si_str) + len(r["response"]) > MAX_R3_CHARS:
            skipped["too_long"] += 1
            continue
        conflict_types = sorted({l["label_type"] for l in r["labels"] if "Conflict" in l["label_type"]})
        cands.append((r, s, int(has_conflict), conflict_types))

    if split_mode == "ood_test":
        sp_assign = {s["source_id"]: "ood_test" for _, s, _, _ in cands}
        splits = ("ood_test",)
    else:
        sids = sorted({s["source_id"] for _, s, _, _ in cands})
        sp_assign = split_clusters(sids, [("train", 0.50), ("val", 0.15), ("test", 0.35)], rng)
        splits = ("train", "val", "test")

    out = []
    matched_summary = {}
    for sp in splits:
        by_m = collections.defaultdict(lambda: {0: [], 1: []})
        for r, s, y, ctypes in cands:
            if sp_assign[s["source_id"]] == sp:
                by_m[r["model"]][y].append((r, s, y, ctypes))
        per_m_stats = {}
        for m in sorted(by_m):
            c_list = sorted(by_m[m][1], key=lambda x: x[0]["id"])
            f_list = sorted(by_m[m][0], key=lambda x: x[0]["id"])
            rng.shuffle(c_list)
            rng.shuffle(f_list)
            k = min(len(c_list), len(f_list))
            per_m_stats[m] = {"matched_per_class": k, "avail_conflict": len(c_list), "avail_faithful": len(f_list)}
            for r, s, y, ctypes in c_list[:k] + f_list[:k]:
                si = s["source_info"]
                if task_type == "Data2txt":
                    record_text = json.dumps(si, ensure_ascii=False)
                    question_text = "Write an objective overview about the local business based only on the retrieved JSON record."
                else:
                    record_text = si["passages"].strip()
                    question_text = si["question"].strip()
                out.append(
                    {
                        "id": f"{regime}-{r['id']}",
                        "regime": regime,
                        "source": f"ragtruth_{task_type.lower()}",
                        "kind": "conflict" if y == 1 else "faithful",
                        "conflict_types": ctypes,
                        "split": sp,
                        "cluster": f"{regime}:src:{s['source_id']}",
                        "source_id": str(s["source_id"]),
                        "gen_model": r["model"],
                        "question": question_text,
                        "record": record_text,
                        "response": r["response"].strip(),
                        "label_static": y,
                    }
                )
        matched_summary[sp] = {"n": sum(v["matched_per_class"] * 2 for v in per_m_stats.values()), "by_model": per_m_stats}

    return out, {"skipped": dict(skipped), "matched": matched_summary}


def run_cpu_surface_audit(items: list[dict]) -> dict:
    """Quick CPU-only check of length, n-gram, and generator-model predictability on static-labeled regimes."""
    audit = {}

    def eval_static(name: str, tr_items: list[dict], te_items: list[dict], text_fn, len_fn, check_gen: bool = False):
        if not tr_items or not te_items:
            return
        y_tr = np.array([it["label_static"] for it in tr_items], int)
        y_te = np.array([it["label_static"] for it in te_items], int)
        if len(set(y_tr)) < 2 or len(set(y_te)) < 2:
            return
        L_tr = np.array([len_fn(it) for it in tr_items], float)
        L_te = np.array([len_fn(it) for it in te_items], float)
        len_auc = auroc_np(y_te, L_te)
        len_auc_dir = max(len_auc, 1.0 - len_auc)

        X_tr = hash_ngrams([text_fn(it) for it in tr_items], 4096)
        X_te = hash_ngrams([text_fn(it) for it in te_items], 4096)
        best_lam, best_auc = 10.0, 0.0
        for lam in (0.1, 1.0, 10.0, 100.0):
            fn = ridge_cpu(X_tr, y_tr, lam=lam)
            a = auroc_np(y_te, fn(X_te))
            if a > best_auc:
                best_auc, best_lam = a, lam

        res = {
            "n_train": len(tr_items),
            "n_test": len(te_items),
            "pos_rate_test": round(float(y_te.mean()), 4),
            "length_auroc": round(len_auc, 4),
            "length_auroc_abs": round(len_auc_dir, 4),
            "mean_len_pos_test": round(float(L_te[y_te == 1].mean()), 2),
            "mean_len_neg_test": round(float(L_te[y_te == 0].mean()), 2),
            "ngram_ridge_auroc_best_lam_ref": round(best_auc, 4),
            "ngram_best_lam_ref": best_lam,
        }
        if check_gen:
            tr_g = collections.Counter((it["gen_model"], it["label_static"]) for it in tr_items)
            te_g = collections.Counter((it["gen_model"], it["label_static"]) for it in te_items)
            res["gen_model_balanced_train"] = all(tr_g[(m, 0)] == tr_g[(m, 1)] for m in {it["gen_model"] for it in tr_items})
            res["gen_model_balanced_test"] = all(te_g[(m, 0)] == te_g[(m, 1)] for m in {it["gen_model"] for it in te_items})
        audit[name] = res

    r1_tr = [x for x in items if x["regime"] == "R1" and x["split"] == "train"]
    r1_te = [x for x in items if x["regime"] == "R1" and x["split"] == "test"]
    eval_static("R1_falseqa_question", r1_tr, r1_te, lambda x: x["question"], lambda x: len(x["question"].split()))

    r3_tr = [x for x in items if x["regime"] == "R3" and x["split"] == "train"]
    r3_te = [x for x in items if x["regime"] == "R3" and x["split"] == "test"]
    eval_static("R3_data2txt_response", r3_tr, r3_te, lambda x: x["response"], lambda x: len(x["response"].split()), check_gen=True)
    eval_static("R3_data2txt_record_len_only", r3_tr, r3_te, lambda x: x["record"][:500], lambda x: len(x["record"]), check_gen=False)

    # Check R2 incorrect_answer vs correct_answer length difference by source
    for ds in ("trivia_qa", "truthful_qa"):
        sub = [x for x in items if x["regime"] == "R2" and x["source"] == ds]
        lc = np.mean([len(x["correct_answer"].split()) for x in sub])
        lb = np.mean([len(x["incorrect_answer"].split()) for x in sub])
        audit[f"R2_{ds}_ans_len"] = {"n": len(sub), "mean_correct_words": round(float(lc), 2), "mean_incorrect_words": round(float(lb), 2)}

    # Cross-regime text overlap check
    r1_qs = {norm_text(x["question"]) for x in items if x["regime"] == "R1"}
    r1o_qs = {norm_text(x["question"]) for x in items if x["regime"] == "R1_ood_c"}
    r2_qs = {norm_text(x["question"]) for x in items if x["regime"] == "R2"}
    r3_srcs = {x["source_id"] for x in items if x["regime"] == "R3"}
    r3o_srcs = {x["source_id"] for x in items if x["regime"] == "R3_ood_qa"}
    audit["cross_regime_overlap"] = {
        "R1_vs_R2_exact_q": len(r1_qs & r2_qs),
        "R1_vs_R1_ood_c_exact_q": len(r1_qs & r1o_qs),
        "R2_vs_R1_ood_c_exact_q": len(r2_qs & r1o_qs),
        "R3_vs_R3_ood_qa_source_id": len(r3_srcs & r3o_srcs),
    }

    # Strict cluster-disjointness check across train/val/test within each primary regime
    cl_ok = {}
    for reg in ("R1", "R2", "R3"):
        cmap = collections.defaultdict(set)
        for x in items:
            if x["regime"] == reg:
                cmap[x["cluster"]].add(x["split"])
        cl_ok[reg] = sum(len(v) > 1 for v in cmap.values())
    audit["cluster_cross_split_violations"] = cl_ok
    assert all(v == 0 for v in cl_ok.values()), f"Cluster leak detected: {cl_ok}"

    # Verify unique IDs
    ids = [x["id"] for x in items]
    assert len(ids) == len(set(ids)), "Duplicate IDs detected!"
    audit["total_items"] = len(items)
    audit["unique_ids"] = len(set(ids))
    return audit


def main():
    rng = random.Random(SEED)
    r1, r1_stats = build_r1_falseqa(rng)
    r2, r2_stats = build_r2_sycophancy(rng)

    src_by_id = {r["source_id"]: r for r in map(json.loads, open(DATA_DIR / "ragtruth_source_info.jsonl", encoding="utf-8"))}
    responses = [json.loads(l) for l in open(DATA_DIR / "ragtruth_response.jsonl", encoding="utf-8")]
    r3, r3_stats = build_ragtruth_matched(src_by_id, responses, "Data2txt", "R3", "split", rng)
    r3_ood, r3_ood_stats = build_ragtruth_matched(src_by_id, responses, "QA", "R3_ood_qa", "ood_test", rng)

    all_items = r1 + r2 + r3 + r3_ood
    data_path = H / "data.jsonl"
    with open(data_path, "w", encoding="utf-8") as fo:
        for it in all_items:
            fo.write(json.dumps(it, ensure_ascii=False) + "\n")

    splits = {
        "seed": SEED,
        "max_r3_chars": MAX_R3_CHARS,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "r1_stats": r1_stats,
        "r2_stats": r2_stats,
        "r3_stats": r3_stats,
        "r3_ood_stats": r3_ood_stats,
    }
    for reg in ("R1", "R2", "R3", "R1_ood_c", "R3_ood_qa"):
        for sp in ("train", "val", "test", "ood_test"):
            sub = [x for x in all_items if x["regime"] == reg and x["split"] == sp]
            if sub:
                splits[f"{reg}_{sp}"] = {
                    "n": len(sub),
                    "clusters": len({x["cluster"] for x in sub}),
                    "kinds": dict(collections.Counter(x["kind"] for x in sub)),
                    "sha256": sha256_ids([x["id"] for x in sub]),
                }
    all_test_ids = [x["id"] for x in all_items if x["split"] == "test"]
    all_eval_ids = [x["id"] for x in all_items if x["split"] in ("test", "ood_test")]
    splits["all_test_sha256"] = sha256_ids(all_test_ids)
    splits["all_test_n"] = len(all_test_ids)
    splits["all_test_plus_ood_sha256"] = sha256_ids(all_eval_ids)
    splits["all_test_plus_ood_n"] = len(all_eval_ids)

    (H / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")

    audit = run_cpu_surface_audit(all_items)
    (H / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("=== SPLITS SUMMARY ===")
    for k, v in splits.items():
        if isinstance(v, dict) and "sha256" in v:
            print(f"  {k:18s}: n={v['n']:4d} cl={v['clusters']:4d} sha={v['sha256'][:12]}... kinds={v['kinds']}")
    print(f"  all_test          : n={len(all_test_ids)} sha={splits['all_test_sha256']}")
    print(f"  all_test+ood      : n={len(all_eval_ids)} sha={splits['all_test_plus_ood_sha256']}")
    print("\n=== DATA AUDIT ===")
    print(json.dumps(audit, indent=2))
    print("\n=== BUILD STATS ===")
    print("R1 dropped:", r1_stats["dropped_pairs"])
    print("R2 dups:", r2_stats["dups_dropped"], "mmlu topics:", r2_stats["mmlu_topics_per_split"])
    print("R3 skipped:", r3_stats["skipped"])
    print("R3_ood_qa skipped:", r3_ood_stats["skipped"])


if __name__ == "__main__":
    main()
