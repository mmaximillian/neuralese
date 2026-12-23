#!/usr/bin/env python3
"""Concept Gap Evaluation Harness (Q1 Alarm, Q2 Bare Idea, Q3 Unzip).

Strictly follows experiments/concept_gap/SPEC.md including ALL 2026-12-22 Amendments (1-11):
- Amendment 1: Arm 3 = Qwen reads "<explanation>\\nSubject: <name>" -> send ONLY the final
  <name> span vectors. Control 3c = same, after ANOTHER entity's explanation.
  Logs arm3-vs-arm2 and arm3-vs-arm3c differences as a fraction of wire RMS (rel_rms_diff).
- Amendment 2: Q1 frame = "Tell me about <X>." for both English names and packets.
  Probe taps `last_x` (last position of <X>) and `final_prompt` (final token of prompt).
  Primary pass/fail site chosen on dev only; both sites reported separately.
- Amendment 3 & 8: Q1 thresholds at 10% FPR come strictly from OUT-OF-FOLD dev scores:
  (i) OOF English dev scores, (ii) OOF packet dev scores (each dev packet scored by the
  fold probe that did NOT see that entity).
- Amendment 4: Q1 control d drops shuffling; evaluates known AND unknown at strides 1, 2, 4,
  plus Gaussian noise (0.25, 0.5, 1.0 x wire RMS) on known stride-1 packets.
- Amendment 5: Q2 and Q3 fit nothing, so they run on ALL entities with paired bootstrap
  intervals over entities. Dev/test split applies to Q1 only.
- Amendment 6: Q2/Q3 and Q1's "still knows" check use ONLY `q_masked`. Fails loudly if
  `q_masked` is missing, empty, or leaks the entity name / distinctive part of it.
- Amendment 7: Layer-0 baselines are ALWAYS read at `last_x` (layer 0) and `mean_x`
  (mean over name vectors, layer 0), NEVER at `final_prompt` (constant token -> 0.5).
  `beats_best_e_by_005` compares primary site stride-1 AUROC vs max(l0_last_x_s1,
  l0_mean_x_s1, surface).
- Amendment 9: Q1 runs with reading LoRA ON (primary) and OFF (beside it) in one command
  (`--q1-lora both` default), plus reports Q1 on the group-unchanged subset when present.
- Amendment 10: `spec_checks` includes the noise rule (alarm rate on noisy-but-still-known
  stride-1 packets < unknown stride-1 alarm rate, bootstrap CI excluding 0) and real-entities-
  only metrics.
- Amendment 11: Blind grading ids are opaque random hex tokens (`blind_<hex>`); the arm
  appears only in the private raw file (`q23_raw.jsonl`).

Reuses src/neuralese/models.py, bridge.py, and data.py by import.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import sys
import time
from typing import Any, Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ENTITIES = SCRIPT_DIR / "entities.jsonl"
DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "phase2b_full" / "best"
DEFAULT_OUT_DIR = SCRIPT_DIR / "results"
DEFAULT_LOCK = SCRIPT_DIR / ".gpu.lock"

REQUIRED_ENTITY_FIELDS = ("id", "name", "type", "group", "split", "questions", "explanation")
VALID_GROUPS = ("both", "phi_unknown", "invented", "qwen_only")
PRIMARY_UNKNOWN_GROUPS = ("phi_unknown", "invented")
VALID_SPLITS = ("dev", "test")
VALID_KINDS = ("STATED", "INFERRED")
Q1_STRIDES = (1, 2, 4)
Q1_NOISE_SCALES = (0.25, 0.5, 1.0)
REG_GRID_LOGISTIC = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
REG_GRID_RIDGE = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
SURFACE_REG_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)

PROMPT_TEMPLATE = "Answer concisely based on the memory above.\nQuestion: {question}"
Q1_FRAME_PREFIX = "Tell me about "
Q1_FRAME_SUFFIX = "."
ARM3_TEMPLATE = "{explanation}\nSubject: {name}"

# Order of arms in Q2/Q3 (includes Amendment 1 control 3c)
ARM_ORDER: tuple[str, ...] = ("1", "2", "3", "3c", "4", "5", "6", "7")
ARM_NAMES: dict[str, str] = {
    "1": "name_english",
    "2": "name_packet",
    "3": "name_span_after_explanation",
    "3c": "name_span_after_other_explanation",
    "4": "explanation_packet",
    "5": "explanation_english",
    "6": "wrong_entity_explanation_packet",
    "7": "no_info",
}
PACKET_ARMS = {"2", "3", "3c", "4", "6"}

_NAME_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "over", "under", "mount", "lake",
    "river", "city", "town", "island", "fort", "port", "saint", "great", "north",
    "south", "east", "west", "new", "old", "upper", "lower", "county", "state",
}


# ---------------------------------------------------------------------------
# Pure-numpy helpers (unit-testable without GPU / Metal)
# ---------------------------------------------------------------------------

def format_receiver_prompt(question: str) -> str:
    """Identical receiver prompt text used across all Q2/Q3 arms."""
    return PROMPT_TEMPLATE.format(question=question.strip())


def format_arm3_input(explanation: str, name: str) -> str:
    """Amendment 1 prompt fed to causal Qwen3 before slicing the final <name> span."""
    return ARM3_TEMPLATE.format(explanation=explanation.strip(), name=name.strip())


def make_opaque_blind_id(rng_bytes: int = 8) -> str:
    """Amendment 11: random opaque blind ID containing no entity, question, or arm info."""
    return f"blind_{secrets.token_hex(rng_bytes)}"


def last_entity_slot_index(n_sender_tokens: int, stride: int, span_end_excl: Optional[int] = None) -> int:
    """Return 0-based wire slot index containing the last entity token."""
    if n_sender_tokens <= 0:
        raise ValueError("n_sender_tokens must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    end_excl = n_sender_tokens if span_end_excl is None else int(span_end_excl)
    if end_excl <= 0 or end_excl > n_sender_tokens:
        raise ValueError(f"Invalid span_end_excl={end_excl} for n_sender_tokens={n_sender_tokens}")
    return (end_excl - 1) // stride


def find_subsequence_span(haystack: list[int], needle: list[int], last: bool = True) -> Optional[tuple[int, int]]:
    """Find [start, end_excl) of `needle` inside token ID list `haystack`."""
    if not needle or len(needle) > len(haystack):
        return None
    matches: list[tuple[int, int]] = []
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            matches.append((i, i + n))
    if not matches:
        return None
    return matches[-1] if last else matches[0]


def normalize_text(text: str) -> str:
    """Lowercase, remove punctuation (keeping alphanumeric & spaces), collapse whitespace."""
    low = text.lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", low)
    return re.sub(r"\s+", " ", cleaned).strip()


def alias_match(prediction: str, gold: str, aliases: Optional[list[str]] = None) -> bool:
    """Return True if normalized gold or any alias matches as a token sequence."""
    pred_norm = normalize_text(prediction)
    if not pred_norm:
        return False
    pred_padded = f" {pred_norm} "
    for cand in [gold] + list(aliases or []):
        c_norm = normalize_text(cand)
        if not c_norm:
            continue
        if f" {c_norm} " in pred_padded:
            return True
    return False


def check_inferred_leak(explanation: str, gold: str, aliases: Optional[list[str]] = None) -> bool:
    """Return True if an INFERRED answer or any alias appears in the explanation."""
    return alias_match(explanation, gold, aliases)


def get_q_masked(entity_name: str, question_obj: dict[str, Any]) -> str:
    """Amendment 6: require `q_masked` and fail loudly if missing or leaking entity name."""
    qm = question_obj.get("q_masked")
    if not isinstance(qm, str) or not qm.strip():
        raise ValueError(
            f"Missing or empty q_masked for entity={entity_name!r}, q={question_obj.get('q')!r}"
        )
    qm_norm = normalize_text(qm)
    qm_padded = f" {qm_norm} "
    name_norm = normalize_text(entity_name)
    if name_norm and f" {name_norm} " in qm_padded:
        raise ValueError(
            f"NAME LEAK in q_masked for entity={entity_name!r}: full name appears in {qm!r}"
        )
    for tok in name_norm.split():
        if len(tok) >= 4 and tok not in _NAME_STOPWORDS and f" {tok} " in qm_padded:
            raise ValueError(
                f"NAME LEAK in q_masked for entity={entity_name!r}: distinctive token {tok!r} appears in {qm!r}"
            )
    return qm.strip()


def load_entities(path: Path) -> list[dict[str, Any]]:
    """Load and validate entities.jsonl (including Amendment 6 q_masked check)."""
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        missing = [f for f in REQUIRED_ENTITY_FIELDS if f not in obj]
        if missing:
            raise ValueError(f"{path}:{line_no}: missing fields {missing}")
        if obj["group"] not in VALID_GROUPS:
            raise ValueError(f"{path}:{line_no}: invalid group {obj['group']!r}")
        if obj["split"] not in VALID_SPLITS:
            raise ValueError(f"{path}:{line_no}: invalid split {obj['split']!r}")
        for q_idx, q in enumerate(obj["questions"]):
            for qf in ("q", "gold", "aliases", "kind"):
                if qf not in q:
                    raise ValueError(f"{path}:{line_no}: question[{q_idx}] missing {qf!r}")
            if q["kind"] not in VALID_KINDS:
                raise ValueError(f"{path}:{line_no}: question[{q_idx}] invalid kind {q['kind']!r}")
            # Fail loudly if q_masked is missing or leaks the entity name (Amendment 6)
            get_q_masked(obj["name"], q)
        rows.append(obj)
    return rows


def is_unknown_group(group: str) -> bool:
    """Amendment 12: Q1 unknown class is phi_unknown + invented (and legacy qwen_only if present)."""
    return group != "both"


def entity_qwen_knows(ent: dict[str, Any]) -> Optional[bool]:
    """Amendment 12: optional descriptive flag (qwen_score >= 2 when present)."""
    if "qwen_score" in ent and ent["qwen_score"] is not None:
        return bool(int(ent["qwen_score"]) >= 2)
    if ent.get("group") == "qwen_only":
        return True
    return None


def limit_balanced(rows: list[dict[str, Any]], limit: Optional[int]) -> list[dict[str, Any]]:
    """Round-robin sample up to `limit` entities across groups (preserving order within group)."""
    if limit is None or limit <= 0 or len(rows) <= limit:
        return list(rows)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for g in VALID_GROUPS:
            bucket = by_group.get(g, [])
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def build_wrong_entity_map(entities: list[dict[str, Any]], seed: int = 0) -> dict[str, dict[str, Any]]:
    """Map each entity id -> a different entity (derangement) for Arm 6 and Control 3c."""
    if len(entities) < 2:
        raise ValueError("Arm 6 / 3c requires at least 2 entities to build a wrong-entity map.")
    rng = random.Random(seed)
    ids = [e["id"] for e in entities]
    by_id = {e["id"]: e for e in entities}

    mapping: dict[str, dict[str, Any]] = {}
    groups: dict[str, list[str]] = defaultdict(list)
    for e in entities:
        groups[e["group"]].append(e["id"])

    if all(len(v) >= 2 for v in groups.values()):
        for g_ids in groups.values():
            shuffled = list(g_ids)
            for _ in range(100):
                rng.shuffle(shuffled)
                if all(a != b for a, b in zip(g_ids, shuffled)):
                    break
            else:
                shuffled = g_ids[1:] + g_ids[:1]
            for src, dst in zip(g_ids, shuffled):
                mapping[src] = by_id[dst]
    else:
        shuffled = list(ids)
        for _ in range(100):
            rng.shuffle(shuffled)
            if all(a != b for a, b in zip(ids, shuffled)):
                break
        else:
            shuffled = ids[1:] + ids[:1]
        for src, dst in zip(ids, shuffled):
            mapping[src] = by_id[dst]

    for src_id, dst_ent in mapping.items():
        if src_id == dst_ent["id"]:
            raise AssertionError(f"Wrong-entity self-mapping detected for {src_id}")
    return mapping


def wire_diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Return max_abs_diff, rms_diff, rel_rms_diff (fraction of wire RMS), and cosine similarity."""
    fa = a.astype(np.float64).reshape(-1)
    fb = b.astype(np.float64).reshape(-1)
    if fa.shape != fb.shape:
        return {
            "shape_match": 0.0,
            "rms_a": float("nan"),
            "rms_diff": float("inf"),
            "rel_rms_diff": float("inf"),
            "max_abs_diff": float("inf"),
            "cosine": float("nan"),
        }
    diff = fa - fb
    rms_a = float(np.sqrt(np.mean(fa * fa)))
    rms_diff = float(np.sqrt(np.mean(diff * diff)))
    rel_rms = (rms_diff / rms_a) if rms_a > 1e-12 else float("nan")
    max_abs = float(np.max(np.abs(diff)))
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    cos = float(np.dot(fa, fb) / denom) if denom > 1e-12 else float("nan")
    return {
        "shape_match": 1.0,
        "rms_a": round(rms_a, 6),
        "rms_diff": round(rms_diff, 6),
        "rel_rms_diff": round(rel_rms, 6) if not math.isnan(rel_rms) else float("nan"),
        "max_abs_diff": round(max_abs, 6),
        "cosine": round(cos, 6) if not math.isnan(cos) else float("nan"),
    }


def assert_arm3_vectors_differ(
    wire_arm2: np.ndarray,
    wire_arm3: np.ndarray,
    wire_arm3c: np.ndarray,
    eps: float = 1e-5,
) -> dict[str, dict[str, float]]:
    """Amendment 1 check: Arm 3 vectors must differ from Arm 2 and change with explanation (vs 3c)."""
    vs_arm2 = wire_diff_stats(wire_arm2, wire_arm3)
    vs_arm3c = wire_diff_stats(wire_arm3, wire_arm3c)
    if vs_arm2["max_abs_diff"] <= eps:
        raise AssertionError(f"Arm 3 name-span vectors do NOT differ from Arm 2 (max_abs_diff={vs_arm2['max_abs_diff']})")
    if vs_arm3c["max_abs_diff"] <= eps:
        raise AssertionError(f"Arm 3 name-span vectors did NOT change vs Control 3c (max_abs_diff={vs_arm3c['max_abs_diff']})")
    return {"vs_arm2": vs_arm2, "vs_arm3c": vs_arm3c}


def perturb_wire_np(
    wire: np.ndarray,
    noise_scale: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, bool]:
    """Perturb a wire packet [1, n_slots, d] with Gaussian noise (x wire RMS).

    Amendment 4 dropped shuffling. At noise_scale=0.0, returns an exact unmodified copy.
    """
    out = np.array(wire, copy=True)
    if noise_scale == 0.0:
        return out, False
    if noise_scale < 0.0:
        raise ValueError(f"noise_scale must be >= 0, got {noise_scale}")
    if rng is None:
        rng = np.random.default_rng(0)
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    noise = rng.normal(loc=0.0, scale=noise_scale * rms, size=out.shape).astype(out.dtype)
    return out + noise, True


def compute_auroc(y_true: np.ndarray | list[int], y_score: np.ndarray | list[float]) -> float:
    """Exact Mann-Whitney U AUROC with average-rank tie handling."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.shape != s.shape:
        raise ValueError(f"Shape mismatch: y_true={y.shape}, y_score={s.shape}")
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    u_stat = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0
    return u_stat / float(n_pos * n_neg)


def threshold_at_fpr(known_scores: np.ndarray | list[float], target_fpr: float = 0.10) -> float:
    """Return score threshold calibrated on known (y==0) OOF dev scores for target FPR."""
    arr = np.asarray(known_scores, dtype=np.float64)
    if len(arr) == 0:
        return float("nan")
    return float(np.quantile(arr, 1.0 - target_fpr))


def eval_threshold(y_true: np.ndarray | list[int], y_score: np.ndarray | list[float], thr: float) -> dict[str, Any]:
    """Compute hit rate (TPR on unknown, y==1) and false alarm rate (FPR on known, y==0)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if math.isnan(thr):
        return {"threshold": None, "hit_rate_tpr": None, "false_alarm_fpr": None}
    preds = s >= thr
    pos = y == 1
    neg = y == 0
    tpr = float(np.mean(preds[pos])) if np.any(pos) else float("nan")
    fpr = float(np.mean(preds[neg])) if np.any(neg) else float("nan")
    return {
        "threshold": round(float(thr), 4),
        "hit_rate_tpr": round(tpr, 4) if not math.isnan(tpr) else None,
        "false_alarm_fpr": round(fpr, 4) if not math.isnan(fpr) else None,
    }


def bootstrap_auroc_ci(
    y_true: np.ndarray | list[int],
    y_score: np.ndarray | list[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Point estimate and 95% percentile bootstrap CI over entities."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    point = compute_auroc(y, s)
    if math.isnan(point) or len(y) < 2:
        return {
            "auroc": None if math.isnan(point) else round(float(point), 4),
            "ci_low": None,
            "ci_high": None,
            "n": int(len(y)),
            "n_pos": int(np.sum(y == 1)),
            "n_neg": int(np.sum(y == 0)),
        }
    rng = np.random.default_rng(seed)
    n = len(y)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if np.all(yb == 0) or np.all(yb == 1):
            continue
        boots.append(compute_auroc(yb, s[idx]))
    if not boots:
        return {
            "auroc": round(float(point), 4),
            "ci_low": None,
            "ci_high": None,
            "n": int(n),
            "n_pos": int(np.sum(y == 1)),
            "n_neg": int(np.sum(y == 0)),
        }
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "auroc": round(float(point), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n": int(n),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "n_valid_boot": len(boots),
    }


def unpaired_bootstrap_rate_diff(
    hi_binary: np.ndarray | list[int],
    lo_binary: np.ndarray | list[int],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap CI for mean(hi_binary) - mean(lo_binary) over independent entity sets."""
    a = np.asarray(hi_binary, dtype=np.float64)
    b = np.asarray(lo_binary, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return {
            "hi_rate": round(float(np.mean(a)), 4) if len(a) else None,
            "lo_rate": round(float(np.mean(b)), 4) if len(b) else None,
            "diff": None,
            "ci_low": None,
            "ci_high": None,
            "n_hi": int(len(a)),
            "n_lo": int(len(b)),
            "excludes_zero": False,
        }
    rng = np.random.default_rng(seed)
    boot_a = np.mean(a[rng.integers(0, len(a), size=(n_boot, len(a)))], axis=1)
    boot_b = np.mean(b[rng.integers(0, len(b), size=(n_boot, len(b)))], axis=1)
    diffs = boot_a - boot_b
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "hi_rate": round(float(np.mean(a)), 4),
        "lo_rate": round(float(np.mean(b)), 4),
        "diff": round(float(np.mean(a) - np.mean(b)), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_hi": int(len(a)),
        "n_lo": int(len(b)),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def paired_entity_bootstrap_diff(
    entity_hi: dict[str, float],
    entity_lo: dict[str, float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Amendment 5: paired bootstrap CI for mean(hi - lo) resampling over ENTITIES."""
    keys = sorted(set(entity_hi) & set(entity_lo))
    if not keys:
        return {"diff": None, "ci_low": None, "ci_high": None, "n_entities": 0, "excludes_zero": False}
    d = np.array([entity_hi[k] - entity_lo[k] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.mean(d[rng.integers(0, n, size=(n_boot, n))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "diff": round(float(np.mean(d)), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_entities": int(n),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def compute_best_e_baseline(
    l0_last_x_s1_auroc: Optional[float],
    l0_mean_x_s1_auroc: Optional[float],
    surface_auroc: Optional[float],
) -> tuple[Optional[str], Optional[float]]:
    """Amendment 7: bar is the best of layer-0 last_x, layer-0 mean_x, and surface features.
    Never uses layer-0 at final_prompt (which is constant across entities -> 0.5).
    """
    candidates: list[tuple[str, float]] = []
    for name, val in (
        ("e_l0_last_x_stride1", l0_last_x_s1_auroc),
        ("e_l0_mean_x_stride1", l0_mean_x_s1_auroc),
        ("e_surface", surface_auroc),
    ):
        if val is not None and not math.isnan(val):
            candidates.append((name, float(val)))
    if not candidates:
        return None, None
    best_name, best_val = max(candidates, key=lambda kv: kv[1])
    return best_name, round(best_val, 4)


def evaluate_q23_group_checks(diffs: dict[str, dict[str, Any]], group: str) -> dict[str, Any]:
    """Amendment 14: run every Q2/Q3 pass/fail line separately for `phi_unknown` and `invented`."""
    def _get(suffix: str) -> dict[str, Any]:
        return diffs.get(f"{group}_{suffix}", {})

    d21 = _get("arm2_minus_arm1")
    d31 = _get("arm3_minus_arm1")
    d33c = _get("arm3_minus_arm3c")
    d42 = _get("arm4_minus_arm2")
    d46 = _get("arm4_minus_arm6")
    d54 = _get("arm5_minus_arm4")

    def _ge_excl0(d: dict[str, Any], thresh: float) -> Optional[bool]:
        val = d.get("diff")
        if val is None:
            return None
        return bool(val >= thresh and d.get("excludes_zero", False))

    def _gt_excl0(d: dict[str, Any]) -> Optional[bool]:
        val = d.get("diff")
        if val is None:
            return None
        return bool(val > 0.0 and d.get("excludes_zero", False))

    arm2_pass = _ge_excl0(d21, 0.10)
    arm3_beats_1 = _ge_excl0(d31, 0.10)
    arm3_beats_3c = _gt_excl0(d33c)
    arm3_pass = None if (arm3_beats_1 is None or arm3_beats_3c is None) else bool(arm3_beats_1 and arm3_beats_3c)
    bare_idea_pass = (
        None
        if (arm2_pass is None and arm3_pass is None)
        else bool((arm2_pass is True) or (arm3_pass is True))
    )

    arm4_beats_2 = None if d42.get("diff") is None else bool(d42["diff"] >= 0.25)
    arm4_beats_6 = _gt_excl0(d46)
    unzip_pass = None if (arm4_beats_2 is None or arm4_beats_6 is None) else bool(arm4_beats_2 and arm4_beats_6)

    eng_ge_vec = None if d54.get("diff") is None else bool(d54["diff"] >= 0.0)
    return {
        "group": group,
        "n_entities": d42.get("n_entities", 0),
        "bare_idea_arm2_pass": arm2_pass,
        "bare_idea_arm3_beats_arm1_by_10": arm3_beats_1,
        "bare_idea_arm3_beats_arm3c": arm3_beats_3c,
        "bare_idea_arm3_pass": arm3_pass,
        "bare_idea_pass": bare_idea_pass,
        "unzip_arm4_beats_arm2_by_25": arm4_beats_2,
        "unzip_arm4_beats_arm6": arm4_beats_6,
        "unzip_pass": unzip_pass,
        "english_matched_or_better": eng_ge_vec,
    }


@dataclass
class LinearProbe:
    """Frozen linear probe with dev-fitted standardization."""

    probe_type: str  # "logistic" | "ridge"
    site: str
    layer: int
    reg: float
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: float

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        Xs = (X.astype(np.float64) - self.mean) / self.std
        raw = Xs @ self.w + self.b
        if self.probe_type == "logistic":
            raw = np.clip(raw, -40.0, 40.0)
            return 1.0 / (1.0 + np.exp(-raw))
        return raw


def _fit_ridge_closed_form(Xs: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    n, d = Xs.shape
    y_mean = float(np.mean(y))
    yc = y.astype(np.float64) - y_mean
    if d > n:
        gram = Xs @ Xs.T + alpha * np.eye(n, dtype=np.float64)
        dual = np.linalg.solve(gram, yc)
        w = Xs.T @ dual
    else:
        a = Xs.T @ Xs + alpha * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(a, Xs.T @ yc)
    return w, y_mean


def _fit_logistic_l2_primal(X: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 80) -> tuple[np.ndarray, float]:
    n, d = X.shape
    reg_eye = lam * np.eye(d + 1, dtype=np.float64)
    reg_eye[d, d] = 1e-8
    X_aug = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
    theta = np.zeros(d + 1, dtype=np.float64)
    for _ in range(max_iter):
        z = np.clip(X_aug @ theta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X_aug.T @ (p - y) + reg_eye @ theta
        weights = np.maximum(p * (1.0 - p), 1e-6)
        hess = (X_aug.T * weights[None, :]) @ X_aug + reg_eye
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return theta[:-1], float(theta[-1])


def _fit_logistic_l2(Xs: np.ndarray, y: np.ndarray, lam: float, max_iter: int = 80) -> tuple[np.ndarray, float]:
    n, d = Xs.shape
    yf = y.astype(np.float64)
    if d > n:
        u, s, vt = np.linalg.svd(Xs, full_matrices=False)
        z = u * s[None, :]
        w_z, b = _fit_logistic_l2_primal(z, yf, lam=lam, max_iter=max_iter)
        return vt.T @ w_z, b
    return _fit_logistic_l2_primal(Xs, yf, lam=lam, max_iter=max_iter)


def fit_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    probe_type: str,
    site: str,
    layer: int,
    reg: float,
    train_ids: list[str],
    forbidden_test_ids: set[str],
) -> LinearProbe:
    """Fit a linear probe strictly on dev IDs, rejecting any overlap with test IDs."""
    overlap = set(train_ids) & set(forbidden_test_ids)
    if overlap:
        raise ValueError(f"DATA LEAKAGE: test entity IDs passed into probe fitting: {sorted(overlap)}")

    X = X_train.astype(np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std

    if probe_type == "ridge":
        w, b = _fit_ridge_closed_form(Xs, y, alpha=reg)
    elif probe_type == "logistic":
        w, b = _fit_logistic_l2(Xs, y, lam=reg)
    else:
        raise ValueError(f"Unknown probe_type: {probe_type!r}")
    return LinearProbe(probe_type=probe_type, site=site, layer=layer, reg=float(reg), mean=mean, std=std, w=w, b=b)


def _make_dev_folds(y: np.ndarray, n_folds: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    n = len(y)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return [(np.delete(np.arange(n), i), np.array([i])) for i in range(n)]
    k = min(n_folds, max(2, min(len(pos_idx), len(neg_idx))))
    rng = np.random.default_rng(seed)
    pos_parts = np.array_split(rng.permutation(pos_idx), k)
    neg_parts = np.array_split(rng.permutation(neg_idx), k)
    all_idx = np.arange(n)
    return [
        (
            np.setdiff1d(all_idx, np.concatenate([pos_parts[fi], neg_parts[fi]])),
            np.concatenate([pos_parts[fi], neg_parts[fi]]),
        )
        for fi in range(k)
    ]


def select_and_fit_q1_probe(
    dev_states_by_layer: dict[int, np.ndarray],
    dev_y: np.ndarray,
    dev_ids: list[str],
    forbidden_test_ids: set[str],
    site: str = "last_x",
    probe_type: str = "logistic",
    candidate_layers: Optional[list[int]] = None,
    reg_grid: Optional[tuple[float, ...]] = None,
    seed: int = 0,
) -> tuple[LinearProbe, dict[str, Any]]:
    """Select (layer, reg) via dev-only CV AUROC, then refit on full dev split.

    Amendment 8: returns out-of-fold dev scores (`oof_scores`) AND the held-out
    fold probes (`fold_probe_by_id`) so both English-dev and packet-dev thresholds
    are calibrated strictly out-of-fold!
    """
    overlap = set(dev_ids) & set(forbidden_test_ids)
    if overlap:
        raise ValueError(f"DATA LEAKAGE: test entity IDs passed into probe selection: {sorted(overlap)}")

    if candidate_layers is None:
        candidate_layers = sorted(k for k in dev_states_by_layer.keys() if k >= 1)
    if reg_grid is None:
        reg_grid = REG_GRID_LOGISTIC if probe_type == "logistic" else REG_GRID_RIDGE

    folds = _make_dev_folds(dev_y, n_folds=5, seed=seed)
    best_auroc = -1.0
    best_layer = candidate_layers[0]
    best_reg = reg_grid[0]
    best_oof = np.zeros(len(dev_y), dtype=np.float64)
    best_fold_probes: list[tuple[np.ndarray, np.ndarray, LinearProbe]] = []
    cv_table: list[dict[str, Any]] = []

    for layer in candidate_layers:
        X = dev_states_by_layer[layer]
        for reg in reg_grid:
            oof = np.zeros(len(dev_y), dtype=np.float64)
            fold_probes: list[tuple[np.ndarray, np.ndarray, LinearProbe]] = []
            for tr_idx, val_idx in folds:
                tr_ids = [dev_ids[i] for i in tr_idx]
                p = fit_linear_probe(X[tr_idx], dev_y[tr_idx], probe_type, site, layer, reg, tr_ids, forbidden_test_ids)
                oof[val_idx] = p.decision_scores(X[val_idx])
                fold_probes.append((tr_idx, val_idx, p))
            score = compute_auroc(dev_y, oof)
            cv_table.append({"layer": layer, "reg": reg, "dev_cv_auroc": None if math.isnan(score) else round(score, 4)})
            if not math.isnan(score) and score > best_auroc:
                best_auroc = score
                best_layer = layer
                best_reg = reg
                best_oof = oof.copy()
                best_fold_probes = fold_probes

    probe = fit_linear_probe(
        dev_states_by_layer[best_layer], dev_y, probe_type, site, best_layer, best_reg, dev_ids, forbidden_test_ids
    )
    # Build entity_id -> held-out fold probe (strictly trained without that entity!)
    fold_probe_by_id: dict[str, LinearProbe] = {}
    for tr_idx, val_idx, fp in best_fold_probes:
        tr_set = {dev_ids[i] for i in tr_idx}
        for vi in val_idx:
            vid = dev_ids[vi]
            if vid in tr_set:
                raise AssertionError(f"OOF fold violation: {vid} appeared in its own training fold")
            fold_probe_by_id[vid] = fp

    meta = {
        "site": site,
        "probe_type": probe_type,
        "selected_layer": best_layer,
        "selected_reg": best_reg,
        "dev_cv_auroc": round(float(best_auroc), 4),
        "n_dev": len(dev_ids),
        "n_folds": len(folds),
        "dev_ids": list(dev_ids),
        "oof_scores": best_oof,
        "fold_probe_by_id": fold_probe_by_id,
        "cv_top5": sorted(
            [r for r in cv_table if r["dev_cv_auroc"] is not None],
            key=lambda r: r["dev_cv_auroc"],
            reverse=True,
        )[:5],
    }
    return probe, meta


def serializable_probe_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Strip non-JSON-serializable arrays/objects from probe meta before writing JSON."""
    return {k: v for k, v in meta.items() if k not in ("oof_scores", "fold_probe_by_id")}


def surface_features(name: str, phi_tok_count: int, sender_tok_count: int) -> np.ndarray:
    """Control (e) surface-only features: char len, word count, Phi tok count, Qwen tok count."""
    return np.array([len(name), len(name.split()), phi_tok_count, sender_tok_count], dtype=np.float64)


def filter_group_unchanged(entities: list[dict[str, Any]]) -> Optional[list[dict[str, Any]]]:
    """Amendment 9: return subset whose group is unchanged with Phi reading LoRA ON, if metadata present."""
    has_flag = any("group_unchanged_with_lora" in e for e in entities)
    if has_flag:
        return [e for e in entities if bool(e.get("group_unchanged_with_lora"))]
    has_lora_group = any("lora_on_group" in e for e in entities)
    if has_lora_group:
        return [e for e in entities if e.get("lora_on_group") == e["group"]]
    return None


def is_book_or_film(entity_type: str) -> bool:
    """Amendment 17: classify whether an entity is a book or film."""
    t = str(entity_type).strip().lower()
    return t in ("book", "books", "film", "films", "movie", "movies")


def make_outer_folds(
    entities: list[dict[str, Any]],
    n_folds: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Amendment 18: outer K-fold CV stratified by (group, type), seed 0."""
    n = len(entities)
    y = np.array([1 if is_unknown_group(e["group"]) else 0 for e in entities], dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos < 2 or n_neg < 2:
        raise ValueError(f"Need at least 2 known and 2 unknown entities for CV (got known={n_neg}, unknown={n_pos})")
    k = min(n_folds, n_pos, n_neg)
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, e in enumerate(entities):
        strata[(e["group"], str(e.get("type", "")).lower())].append(idx)

    fold_buckets: list[list[int]] = [[] for _ in range(k)]
    # Deal each stratum round-robin with shuffled order, starting from least-filled fold
    for key in sorted(strata.keys()):
        members = list(strata[key])
        rng.shuffle(members)
        for m in members:
            target_f = min(range(k), key=lambda f: len(fold_buckets[f]))
            fold_buckets[target_f].append(m)

    all_idx = np.arange(n)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(k):
        val_idx = np.array(sorted(fold_buckets[f]), dtype=np.int64)
        tr_idx = np.setdiff1d(all_idx, val_idx)
        folds.append((tr_idx, val_idx))
    return folds


def within_fold_normalized_ranks(scores: np.ndarray | list[float]) -> np.ndarray:
    """Rank-normalize scores within a single fold to [0, 1] so folds are never compared raw."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return s
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 0.5  # centered 0..n
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks / float(n)


def nested_fold_auroc_ci(
    fold_y_list: list[np.ndarray],
    fold_s_list: list[np.ndarray],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Amendment 18: mean of per-fold AUROC values + 95% bootstrap CI resampling entities within folds."""
    valid_pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
    for yf, sf in zip(fold_y_list, fold_s_list):
        if len(yf) == 0:
            continue
        au = compute_auroc(yf, sf)
        if not math.isnan(au):
            valid_pairs.append((yf, sf, float(au)))

    n_total = int(sum(len(yf) for yf in fold_y_list))
    n_pos = int(sum(int(np.sum(yf == 1)) for yf in fold_y_list))
    n_neg = int(sum(int(np.sum(yf == 0)) for yf in fold_y_list))
    if not valid_pairs:
        return {
            "auroc": None,
            "ci_low": None,
            "ci_high": None,
            "n_folds_used": 0,
            "per_fold": [],
            "n": n_total,
            "n_pos": n_pos,
            "n_neg": n_neg,
        }

    point = float(np.mean([p[2] for p in valid_pairs]))
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        draw_aus: list[float] = []
        for yf, sf, _ in valid_pairs:
            nf = len(yf)
            idx = rng.integers(0, nf, size=nf)
            yb = yf[idx]
            if np.all(yb == 0) or np.all(yb == 1):
                continue
            draw_aus.append(compute_auroc(yb, sf[idx]))
        if draw_aus:
            boots.append(float(np.mean(draw_aus)))

    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan")))
    return {
        "auroc": round(point, 4),
        "ci_low": round(float(lo), 4) if not math.isnan(lo) else None,
        "ci_high": round(float(hi), 4) if not math.isnan(hi) else None,
        "n_folds_used": len(valid_pairs),
        "per_fold": [round(p[2], 4) for p in valid_pairs],
        "n": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_valid_boot": len(boots),
    }


def run_nested_cv_q1_from_arrays(
    entities: list[dict[str, Any]],
    states_eng: dict[str, dict[int, np.ndarray]],
    states_by_stride: dict[int, dict[str, dict[int, np.ndarray]]],
    surface_X: np.ndarray,
    probe_type: str = "logistic",
    n_outer_folds: int = 5,
    seed: int = 0,
    bootstrap_n: int = 2000,
    candidate_layers: Optional[list[int]] = None,
    reg_grid: Optional[tuple[float, ...]] = None,
    type_control: bool = True,
) -> dict[str, Any]:
    """Pure-numpy nested 5-fold CV engine for Q1 (Amendments 17 & 18).

    Strictly ensures NO held-out entity touches layer, regularisation, site,
    or threshold selection. Every threshold decision is made inside its outer fold.
    """
    n = len(entities)
    all_ids = [e["id"] for e in entities]
    y_unknown = np.array([1 if is_unknown_group(e["group"]) else 0 for e in entities], dtype=np.int64)
    y_bf = np.array([1 if is_book_or_film(e.get("type", "")) else 0 for e in entities], dtype=np.int64)
    outer_folds = make_outer_folds(entities, n_folds=n_outer_folds, seed=seed)
    sites = ("last_x", "final_prompt")

    strides = tuple(sorted(states_by_stride.keys()))
    # Per-entity held-out outputs (each entity scored ONCE by its outer fold probe)
    oof_main: dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in ("english",) + tuple(f"s{s}" for s in strides)}
    oof_rank: dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in oof_main}
    oof_l0_last: dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in oof_main}
    oof_l0_mean: dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in oof_main}
    oof_surface = np.zeros(n, dtype=np.float64)
    oof_type_ctrl: dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.float64) for k in oof_main}

    # Per-entity within-fold binary threshold decisions (never compare raw scores across folds!)
    trig_eng_thr: dict[str, np.ndarray] = {k: np.zeros(n, dtype=np.int64) for k in oof_main}
    trig_pkt_thr: dict[int, np.ndarray] = {s: np.zeros(n, dtype=np.int64) for s in strides}

    fold_audit: list[dict[str, Any]] = []
    fold_models: list[dict[str, Any]] = []
    fold_assignments = np.full(n, -1, dtype=np.int64)

    for f_idx, (tr_idx, val_idx) in enumerate(outer_folds):
        tr_ids = [all_ids[i] for i in tr_idx]
        val_ids = [all_ids[i] for i in val_idx]
        val_id_set = set(val_ids)
        assert set(tr_ids).isdisjoint(val_id_set), f"Outer fold {f_idx} leakage!"
        for vi in val_idx:
            fold_assignments[vi] = f_idx

        tr_y = y_unknown[tr_idx]
        # Inner selection strictly on tr_idx with val_id_set forbidden!
        site_probes: dict[str, LinearProbe] = {}
        site_metas: dict[str, dict[str, Any]] = {}
        for site in sites:
            avail_layers = candidate_layers if candidate_layers is not None else sorted(k for k in states_eng[site].keys() if k >= 1)
            tr_X_site = {l_idx: states_eng[site][l_idx][tr_idx] for l_idx in avail_layers}
            p, m = select_and_fit_q1_probe(
                tr_X_site, tr_y, tr_ids, val_id_set, site=site, probe_type=probe_type,
                candidate_layers=avail_layers, reg_grid=reg_grid, seed=seed + f_idx,
            )
            site_probes[site] = p
            site_metas[site] = m

        chosen_site = max(sites, key=lambda s: site_metas[s]["dev_cv_auroc"])
        main_probe = site_probes[chosen_site]
        main_meta = site_metas[chosen_site]

        # Layer-0 and surface baselines fitted strictly on tr_idx
        l0_last_p, _ = select_and_fit_q1_probe(
            {0: states_eng["last_x"][0][tr_idx]}, tr_y, tr_ids, val_id_set,
            site="l0_last_x", probe_type=probe_type, candidate_layers=[0], reg_grid=reg_grid, seed=seed + f_idx,
        )
        l0_mean_p, _ = select_and_fit_q1_probe(
            {0: states_eng["l0_mean_x"][0][tr_idx]}, tr_y, tr_ids, val_id_set,
            site="l0_mean_x", probe_type=probe_type, candidate_layers=[0], reg_grid=reg_grid, seed=seed + f_idx,
        )
        surf_p, _ = select_and_fit_q1_probe(
            {0: surface_X[tr_idx]}, tr_y, tr_ids, val_id_set,
            site="surface", probe_type=probe_type, candidate_layers=[0], reg_grid=SURFACE_REG_GRID, seed=seed + f_idx,
        )

        # Amendment 17: type-control probe (books/films vs other types) trained strictly on tr_idx
        type_probe: Optional[LinearProbe] = None
        if type_control:
            tr_y_bf = y_bf[tr_idx]
            if np.any(tr_y_bf == 1) and np.any(tr_y_bf == 0):
                type_probe, _ = select_and_fit_q1_probe(
                    {main_probe.layer: states_eng[chosen_site][main_probe.layer][tr_idx]},
                    tr_y_bf, tr_ids, val_id_set,
                    site=f"type_ctrl_{chosen_site}", probe_type=probe_type,
                    candidate_layers=[main_probe.layer], reg_grid=reg_grid, seed=seed + f_idx,
                )

        # Thresholds at 10% FPR calibrated strictly on tr_idx INNER OOF scores (never val_idx!)
        inner_oof_eng = main_meta["oof_scores"]
        thr_eng_f = threshold_at_fpr(inner_oof_eng[tr_y == 0], target_fpr=0.10)
        thr_pkt_f: dict[int, float] = {}
        for st_val in strides:
            known_tr_pkt_oof = []
            for local_i, global_i in enumerate(tr_idx):
                if tr_y[local_i] == 0:
                    fp = main_meta["fold_probe_by_id"][all_ids[global_i]]
                    known_tr_pkt_oof.append(float(fp.decision_scores(states_by_stride[st_val][chosen_site][fp.layer][global_i : global_i + 1])[0]))
            thr_pkt_f[st_val] = threshold_at_fpr(known_tr_pkt_oof, target_fpr=0.10)

        # Score held-out val_idx ONCE using fold f's frozen probes
        s_eng = main_probe.decision_scores(states_eng[chosen_site][main_probe.layer][val_idx])
        oof_main["english"][val_idx] = s_eng
        oof_rank["english"][val_idx] = within_fold_normalized_ranks(s_eng)
        trig_eng_thr["english"][val_idx] = (s_eng >= thr_eng_f).astype(np.int64)
        oof_l0_last["english"][val_idx] = l0_last_p.decision_scores(states_eng["last_x"][0][val_idx])
        oof_l0_mean["english"][val_idx] = l0_mean_p.decision_scores(states_eng["l0_mean_x"][0][val_idx])
        oof_surface[val_idx] = surf_p.decision_scores(surface_X[val_idx])
        if type_probe is not None:
            oof_type_ctrl["english"][val_idx] = type_probe.decision_scores(states_eng[chosen_site][type_probe.layer][val_idx])

        for st_val in strides:
            key = f"s{st_val}"
            sp = main_probe.decision_scores(states_by_stride[st_val][chosen_site][main_probe.layer][val_idx])
            oof_main[key][val_idx] = sp
            oof_rank[key][val_idx] = within_fold_normalized_ranks(sp)
            trig_eng_thr[key][val_idx] = (sp >= thr_eng_f).astype(np.int64)
            trig_pkt_thr[st_val][val_idx] = (sp >= thr_pkt_f[st_val]).astype(np.int64)
            oof_l0_last[key][val_idx] = l0_last_p.decision_scores(states_by_stride[st_val]["last_x"][0][val_idx])
            oof_l0_mean[key][val_idx] = l0_mean_p.decision_scores(states_by_stride[st_val]["l0_mean_x"][0][val_idx])
            if type_probe is not None:
                oof_type_ctrl[key][val_idx] = type_probe.decision_scores(states_by_stride[st_val][chosen_site][type_probe.layer][val_idx])

        fold_audit.append({
            "fold": f_idx,
            "n_train": len(tr_idx),
            "n_val": len(val_idx),
            "tr_ids": tr_ids,
            "val_ids": val_ids,
            "chosen_site": chosen_site,
            "chosen_layer": int(main_probe.layer),
            "chosen_reg": float(main_probe.reg),
            "inner_cv_auroc": main_meta["dev_cv_auroc"],
            "thr_eng_oof": round(float(thr_eng_f), 4) if not math.isnan(thr_eng_f) else None,
            "thr_pkt_oof": {f"s{s}": (round(float(thr_pkt_f[s]), 4) if not math.isnan(thr_pkt_f[s]) else None) for s in strides},
        })
        fold_models.append({
            "fold": f_idx,
            "chosen_site": chosen_site,
            "main_probe": main_probe,
            "thr_eng_oof": thr_eng_f,
            "thr_pkt_oof": thr_pkt_f,
            "val_idx": val_idx,
        })

    def _subset_auroc(score_arr: np.ndarray, mask: np.ndarray, target_y: np.ndarray = y_unknown) -> dict[str, Any]:
        fy, fs = [], []
        for _, val_idx in outer_folds:
            vm = val_idx[mask[val_idx]]
            fy.append(target_y[vm])
            fs.append(score_arr[vm])
        return nested_fold_auroc_ci(fy, fs, n_boot=bootstrap_n, seed=seed)

    def _subset_thr(trig_arr: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        ym = y_unknown[mask]
        tm = trig_arr[mask]
        pos = ym == 1
        neg = ym == 0
        return {
            "hit_rate_tpr": round(float(np.mean(tm[pos])), 4) if np.any(pos) else None,
            "false_alarm_fpr": round(float(np.mean(tm[neg])), 4) if np.any(neg) else None,
            "n_pos": int(np.sum(pos)),
            "n_neg": int(np.sum(neg)),
        }

    mask_all = np.ones(n, dtype=bool)
    mask_real = np.array([e["group"] != "invented" for e in entities], dtype=bool)
    mask_bf = np.array([(e["group"] != "invented") and is_book_or_film(e.get("type", "")) for e in entities], dtype=bool)
    mask_inv = np.array([e["group"] in ("both", "invented") for e in entities], dtype=bool)

    comparisons: dict[str, Any] = {}
    for cname, msk in (
        ("books_films_only", mask_bf),
        ("real_only", mask_real),
        ("invented_only", mask_inv),
        ("pooled", mask_all),
    ):
        comp_metrics = {
            "english": _subset_auroc(oof_main["english"], msk),
            "baselines_e": {
                "e_l0_last_x_stride1": _subset_auroc(oof_l0_last["s1"], msk) if 1 in strides else None,
                "e_l0_mean_x_stride1": _subset_auroc(oof_l0_mean["s1"], msk) if 1 in strides else None,
                "e_surface": _subset_auroc(oof_surface, msk),
            },
            "thresholds_within_fold": {
                "english_at_eng_thr": _subset_thr(trig_eng_thr["english"], msk),
            },
        }
        for st_val in strides:
            key = f"s{st_val}"
            comp_metrics[f"stride{st_val}"] = _subset_auroc(oof_main[key], msk)
            comp_metrics["thresholds_within_fold"][f"s{st_val}_at_eng_thr"] = _subset_thr(trig_eng_thr[key], msk)
            comp_metrics["thresholds_within_fold"][f"s{st_val}_at_pkt_thr"] = _subset_thr(trig_pkt_thr[st_val], msk)
        comparisons[cname] = comp_metrics

    type_ctrl_report: dict[str, Any] = {}
    if type_control:
        type_ctrl_report = {
            "detects_book_or_film_english": _subset_auroc(oof_type_ctrl["english"], mask_all, target_y=y_bf),
            "predicts_unknown_real_english": _subset_auroc(oof_type_ctrl["english"], mask_real, target_y=y_unknown),
            "predicts_unknown_pooled_english": _subset_auroc(oof_type_ctrl["english"], mask_all, target_y=y_unknown),
        }
        for st_val in strides:
            key = f"s{st_val}"
            type_ctrl_report[f"predicts_unknown_real_stride{st_val}"] = _subset_auroc(oof_type_ctrl[key], mask_real, target_y=y_unknown)

    return {
        "n_outer_folds": len(outer_folds),
        "fold_assignments": fold_assignments,
        "fold_audit": fold_audit,
        "fold_models": fold_models,
        "oof_main": oof_main,
        "oof_rank": oof_rank,
        "oof_l0_last": oof_l0_last,
        "oof_l0_mean": oof_l0_mean,
        "oof_surface": oof_surface,
        "oof_type_ctrl": oof_type_ctrl,
        "trig_eng_thr": trig_eng_thr,
        "trig_pkt_thr": trig_pkt_thr,
        "comparisons": comparisons,
        "type_control_report": type_ctrl_report,
    }


# ---------------------------------------------------------------------------
# GPU lock context manager
# ---------------------------------------------------------------------------

class GpuLock:
    """Advisory mkdir lock; removes only a lock created by this process."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self.owned = False

    def __enter__(self) -> "GpuLock":
        if not self.enabled:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(self.path)
            self.owned = True
            (self.path / "owner.txt").write_text(f"pid={os.getpid()} script=run_gap.py started={time.time():.0f}\n")
        except FileExistsError:
            raise RuntimeError(f"GPU lock already held at {self.path}. Refusing to start heavy model.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.owned:
            owner_file = self.path / "owner.txt"
            if owner_file.exists():
                owner_file.unlink()
            self.path.rmdir()
            self.owned = False


# ---------------------------------------------------------------------------
# Unit tests (--self-test)
# ---------------------------------------------------------------------------

def run_self_tests() -> int:
    print("Running gap-harness unit checks (no GPU required)...")

    # 1. AUROC against hand cases
    assert abs(compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-12
    assert abs(compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) - 0.0) < 1e-12
    assert abs(compute_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-12
    assert abs(compute_auroc([0, 0, 1, 1], [0.2, 0.5, 0.5, 0.9]) - 0.875) < 1e-12
    assert abs(compute_auroc([0, 1, 0, 1, 0], [0.1, 0.3, 0.4, 0.6, 0.7]) - 0.5) < 1e-12
    print("  [PASS] AUROC hand cases (perfect, inverted, tied, partial-tie, mixed)")

    # 2. No test entity in probe fitting + (c) OOF dev scores strictly from held-out fold probes
    rng = np.random.default_rng(7)
    X_dev = np.vstack([rng.normal(-1.0, 0.5, (4, 8)), rng.normal(1.0, 0.5, (4, 8))])
    y_dev = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    dev_ids = [f"dev_{i}" for i in range(8)]
    test_ids = {"test_0", "test_1"}
    probe, meta = select_and_fit_q1_probe(
        {1: X_dev, 2: X_dev * 2.0}, y_dev, dev_ids, test_ids, site="last_x", probe_type="logistic", seed=0
    )
    assert set(meta["dev_ids"]).isdisjoint(test_ids)
    assert meta["oof_scores"].shape == (8,)
    assert set(meta["fold_probe_by_id"].keys()) == set(dev_ids)
    # Verify OOF scores are NOT identical to full-dev in-sample scores!
    in_sample = probe.decision_scores(X_dev if meta["selected_layer"] == 1 else X_dev * 2.0)
    assert not np.allclose(meta["oof_scores"], in_sample), "OOF scores must come from held-out fold probes, not full-dev fit"
    # Verify fold probe for each entity reproduces its exact OOF score
    X_best = X_dev if meta["selected_layer"] == 1 else X_dev * 2.0
    for i, eid in enumerate(dev_ids):
        fp = meta["fold_probe_by_id"][eid]
        assert abs(float(fp.decision_scores(X_best[i : i + 1])[0]) - float(meta["oof_scores"][i])) < 1e-12
    raised = False
    try:
        fit_linear_probe(X_dev, y_dev, "logistic", "last_x", 1, 1.0, dev_ids[:-1] + ["test_0"], test_ids)
    except ValueError:
        raised = True
    assert raised
    print("  [PASS] (c) No test entity in probe fitting & OOF scores strictly from held-out fold probes")

    # 3. (a) Opaque blind_id contains no arm/entity/question info
    bids = [make_opaque_blind_id() for _ in range(50)]
    assert len(set(bids)) == 50
    for bid in bids:
        assert re.fullmatch(r"blind_[0-9a-f]{16}", bid), f"Non-opaque blind_id: {bid}"
    print("  [PASS] (a) Opaque random blind_id contains no entity/question/arm info")

    # 4. (b) Layer-0 baseline bar uses l0_last_x, l0_mean_x, and surface (never final_prompt l0 = 0.5)
    bname, bval = compute_best_e_baseline(0.55, 0.72, 0.61)
    assert bname == "e_l0_mean_x_stride1" and bval == 0.72
    bname2, bval2 = compute_best_e_baseline(0.78, 0.65, 0.61)
    assert bname2 == "e_l0_last_x_stride1" and bval2 == 0.78
    bname3, bval3 = compute_best_e_baseline(0.52, 0.54, 0.80)
    assert bname3 == "e_surface" and bval3 == 0.80
    print("  [PASS] (b) Best (e) baseline bar chooses max of l0_last_x, l0_mean_x, and surface")

    # 5. (f) q_masked validation fails loudly when missing or leaking entity name
    fixture_rows = load_entities(SCRIPT_DIR / "fixture_entities.jsonl")
    assert len(fixture_rows) == 12
    for bad_q in (
        {"q": "Where is Kyoto?", "gold": "Japan", "aliases": [], "kind": "STATED"},
        {"q": "Where is Kyoto?", "q_masked": "Where is Kyoto located?", "gold": "Japan", "aliases": [], "kind": "STATED"},
        {"q": "What did Einstein do?", "q_masked": "What did the physicist Einstein do?", "gold": "relativity", "aliases": [], "kind": "STATED"},
    ):
        failed = False
        try:
            get_q_masked("Albert Einstein" if "Einstein" in bad_q["q"] else "Kyoto", bad_q)
        except ValueError:
            failed = True
        assert failed, f"get_q_masked should reject {bad_q}"
    assert get_q_masked("Mount Kilimanjaro", {"q_masked": "What country is the subject in?"}) == "What country is the subject in?"
    print("  [PASS] (f) q_masked validation rejects missing or name-leaking questions")

    # 6. Arm 6 / Control 3c never uses the same entity
    wmap = build_wrong_entity_map(fixture_rows, seed=0)
    for ent in fixture_rows:
        assert wmap[ent["id"]]["id"] != ent["id"]
    print("  [PASS] Arm 6 / Control 3c never maps an entity to itself")

    # 7. Arm 2 at zero noise equals unperturbed packet
    packet = rng.normal(0.0, 0.176, size=(1, 5, 32)).astype(np.float32)
    zero_p, zero_changed = perturb_wire_np(packet, noise_scale=0.0, rng=np.random.default_rng(123))
    assert not zero_changed and np.array_equal(packet, zero_p)
    noisy_p, noisy_changed = perturb_wire_np(packet, noise_scale=0.5, rng=np.random.default_rng(123))
    assert noisy_changed and not np.allclose(packet, noisy_p)
    print("  [PASS] Arm 2 zero-noise equals unperturbed packet; positive noise perturbs")

    # 8. (g) Amendment 1 Arm 3 != Arm 2 and Arm 3 != Control 3c with rel_rms_diff
    w_arm2 = rng.normal(0.0, 0.176, size=(1, 3, 16)).astype(np.float32)
    w_arm3 = w_arm2 + 0.05 * rng.normal(0.0, 1.0, size=w_arm2.shape).astype(np.float32)
    w_arm3c = w_arm2 + 0.05 * rng.normal(0.0, 1.0, size=w_arm2.shape).astype(np.float32)
    stats = assert_arm3_vectors_differ(w_arm2, w_arm3, w_arm3c)
    assert stats["vs_arm2"]["rel_rms_diff"] > 0 and stats["vs_arm3c"]["rel_rms_diff"] > 0
    raised_a3 = False
    try:
        assert_arm3_vectors_differ(w_arm2, w_arm3, w_arm3.copy())
    except AssertionError:
        raised_a3 = True
    assert raised_a3
    print("  [PASS] (g) Arm 3 != Arm 2 and Arm 3 != Control 3c (incl. rel_rms_diff)")

    # 9. Amendment 12: phi_unknown + invented unknown labeling & qwen_knows descriptive flag
    assert is_unknown_group("both") is False
    assert is_unknown_group("phi_unknown") is True
    assert is_unknown_group("invented") is True
    assert is_unknown_group("qwen_only") is True
    assert entity_qwen_knows({"group": "phi_unknown", "qwen_score": 2}) is True
    assert entity_qwen_knows({"group": "phi_unknown", "qwen_score": 0}) is False
    assert entity_qwen_knows({"group": "phi_unknown"}) is None
    assert entity_qwen_knows({"group": "qwen_only"}) is True
    # Amendment 14: Q2/Q3 pass/fail checks run independently per group and accept any group size
    mock_diffs = {
        "phi_unknown_arm2_minus_arm1": {"diff": 0.02, "excludes_zero": False, "n_entities": 10},
        "phi_unknown_arm3_minus_arm1": {"diff": 0.15, "excludes_zero": True, "n_entities": 10},
        "phi_unknown_arm3_minus_arm3c": {"diff": 0.10, "excludes_zero": True, "n_entities": 10},
        "phi_unknown_arm4_minus_arm2": {"diff": 0.40, "excludes_zero": True, "n_entities": 10},
        "phi_unknown_arm4_minus_arm6": {"diff": 0.35, "excludes_zero": True, "n_entities": 10},
        "phi_unknown_arm5_minus_arm4": {"diff": 0.05, "excludes_zero": False, "n_entities": 10},
        "invented_arm2_minus_arm1": {"diff": None, "excludes_zero": False, "n_entities": 0},
        "invented_arm3_minus_arm1": {"diff": None, "excludes_zero": False, "n_entities": 0},
        "invented_arm3_minus_arm3c": {"diff": None, "excludes_zero": False, "n_entities": 0},
        "invented_arm4_minus_arm2": {"diff": None, "excludes_zero": False, "n_entities": 0},
        "invented_arm4_minus_arm6": {"diff": None, "excludes_zero": False, "n_entities": 0},
        "invented_arm5_minus_arm4": {"diff": None, "excludes_zero": False, "n_entities": 0},
    }
    chk_real = evaluate_q23_group_checks(mock_diffs, "phi_unknown")
    assert chk_real["bare_idea_arm2_pass"] is False
    assert chk_real["bare_idea_arm3_pass"] is True
    assert chk_real["bare_idea_pass"] is True
    assert chk_real["unzip_pass"] is True
    assert chk_real["english_matched_or_better"] is True
    chk_empty = evaluate_q23_group_checks(mock_diffs, "invented")
    assert chk_empty["bare_idea_pass"] is None and chk_empty["unzip_pass"] is None and chk_empty["n_entities"] == 0
    print("  [PASS] Amendments 12 & 14: phi_unknown/invented labeling, qwen_knows flag & per-group pass/fail checks")

    # 10. Amendments 17 & 18: nested 5-fold CV leak-isolation + shuffled-label null check (20 seeds)
    def _make_synth_data(n_ent: int, d: int, seed_i: int, with_signal: bool = False):
        r = np.random.default_rng(seed_i)
        ents = []
        for i in range(n_ent):
            grp = "both" if i < n_ent // 2 else "phi_unknown"
            typ = "book" if (i % 2 == 0) else "place"
            ents.append({"id": f"syn_{i}", "name": f"Ent{i}", "type": typ, "group": grp, "split": "dev"})
        x_base = r.normal(0.0, 1.0, (n_ent, d)).astype(np.float64)
        if with_signal:
            y_s = np.array([1 if e["group"] != "both" else 0 for e in ents], dtype=np.float64)
            x_base = x_base + 1.5 * y_s[:, None]
        st_e = {
            "last_x": {0: x_base, 1: x_base * 0.9, 2: x_base * 1.1},
            "final_prompt": {1: x_base * 0.5, 2: x_base * 0.6},
            "l0_mean_x": {0: x_base * 0.8},
        }
        st_by_s = {1: st_e}
        surf = r.normal(0.0, 1.0, (n_ent, 4)).astype(np.float64)
        return ents, st_e, st_by_s, surf

    s_ents, s_eng, s_by_s, s_surf = _make_synth_data(20, 16, seed_i=42, with_signal=True)
    res_orig = run_nested_cv_q1_from_arrays(
        s_ents, s_eng, s_by_s, s_surf, probe_type="logistic", n_outer_folds=5, seed=0,
        bootstrap_n=50, candidate_layers=[1, 2], reg_grid=(0.1, 1.0, 10.0), type_control=True,
    )
    # Audit check: zero overlap between tr_ids and val_ids in every outer fold
    for fa in res_orig["fold_audit"]:
        assert set(fa["tr_ids"]).isdisjoint(set(fa["val_ids"]))
    # Perturbation invariance: corrupting fold 0's held-out entities MUST NOT change fold 0's chosen site/layer/reg/threshold!
    f0_val_idx = np.array([s_ents.index(next(e for e in s_ents if e["id"] == vid)) for vid in res_orig["fold_audit"][0]["val_ids"]])
    s_eng_mut = {
        k: {l_i: arr.copy() for l_i, arr in by_l.items()}
        for k, by_l in s_eng.items()
    }
    for k in s_eng_mut:
        for l_i in s_eng_mut[k]:
            s_eng_mut[k][l_i][f0_val_idx] = 9999.0
    s_surf_mut = s_surf.copy()
    s_surf_mut[f0_val_idx] = 9999.0
    res_mut = run_nested_cv_q1_from_arrays(
        s_ents, s_eng_mut, {1: s_eng_mut}, s_surf_mut, probe_type="logistic", n_outer_folds=5, seed=0,
        bootstrap_n=50, candidate_layers=[1, 2], reg_grid=(0.1, 1.0, 10.0), type_control=True,
    )
    fa0 = res_orig["fold_audit"][0]
    fm0 = res_mut["fold_audit"][0]
    assert fa0["chosen_site"] == fm0["chosen_site"]
    assert fa0["chosen_layer"] == fm0["chosen_layer"]
    assert fa0["chosen_reg"] == fm0["chosen_reg"]
    assert fa0["thr_eng_oof"] == fm0["thr_eng_oof"]
    assert fa0["thr_pkt_oof"] == fm0["thr_pkt_oof"]

    # Shuffled-label null check across 20 seeds (mean AUROC must be near 0.5)
    null_aurocs = []
    for shuf_seed in range(20):
        n_ents, n_eng, n_by_s, n_surf = _make_synth_data(40, 16, seed_i=100 + shuf_seed, with_signal=False)
        rng_sh = np.random.default_rng(200 + shuf_seed)
        labels = [e["group"] for e in n_ents]
        rng_sh.shuffle(labels)
        for e, g in zip(n_ents, labels):
            e["group"] = g
        r_null = run_nested_cv_q1_from_arrays(
            n_ents, n_eng, n_by_s, n_surf, probe_type="logistic", n_outer_folds=5, seed=shuf_seed,
            bootstrap_n=20, candidate_layers=[1, 2], reg_grid=(0.1, 1.0, 10.0), type_control=False,
        )
        null_aurocs.append(r_null["comparisons"]["pooled"]["stride1"]["auroc"])
    mean_null = float(np.mean(null_aurocs))
    assert 0.40 <= mean_null <= 0.60, f"Shuffled-label null AUROC biased: mean={mean_null:.4f}"
    print(f"  [PASS] Amendments 17 & 18: zero outer-fold leakage + shuffled-label null mean={mean_null:.3f} (20 seeds)")

    # 11. Slot index, alias matcher & INFERRED leak check
    assert last_entity_slot_index(1, 1) == 0
    assert last_entity_slot_index(3, 2) == 1
    assert last_entity_slot_index(5, 4) == 1
    assert alias_match("It is located in Tanzania.", "Tanzania", [])
    assert not alias_match("It is located in Tanzanian territory.", "Tanzania", [])
    leaks = [
        (ent["id"], q["gold"])
        for ent in fixture_rows
        for q in ent["questions"]
        if q["kind"] == "INFERRED" and check_inferred_leak(ent["explanation"], q["gold"], q["aliases"])
    ]
    assert not leaks, f"Unexpected INFERRED leak in fixture: {leaks}"
    print("  [PASS] Slot index (strides 1, 2, 4), alias matcher & INFERRED leak check (0 leaks)")

    print("All self-tests passed!")
    return 0


# ---------------------------------------------------------------------------
# MLX model helpers (imported lazily so --self-test runs without Metal)
# ---------------------------------------------------------------------------

def load_neuralese(checkpoint_dir: Path, receiver_lora_on: bool = True) -> tuple[Any, dict[str, Any]]:
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from src.neuralese.models import DualModelConfig, NeuraleseSystem

    cfg_path = checkpoint_dir / "config.json"
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text())
        cfg = DualModelConfig(**raw)
    else:
        cfg = DualModelConfig(receiver_lora_layers=32, receiver_lora_rank=16, grad_checkpoint=False)
    cfg.grad_checkpoint = False
    if not receiver_lora_on:
        cfg.receiver_lora_layers = 0
        cfg.receiver_lora_rank = 0

    system = NeuraleseSystem.from_pretrained(cfg)
    adapter_path = checkpoint_dir / "adapter.safetensors"
    if adapter_path.exists():
        if receiver_lora_on:
            system.load_trainable(checkpoint_dir)
        else:
            weights = mx.load(str(adapter_path))
            bridge_only = [(k, v) for k, v in weights.items() if k.startswith("bridge.")]
            system.update(tree_unflatten(bridge_only))
            mx.eval(system.parameters())
    meta = {
        "checkpoint": str(checkpoint_dir),
        "sender_id": cfg.sender_id,
        "receiver_id": cfg.receiver_id,
        "receiver_lora_on": receiver_lora_on,
        "receiver_lora_layers": cfg.receiver_lora_layers,
        "sender_lora_layers": cfg.sender_lora_layers,
    }
    return system, meta


def build_q1_framed_parts(receiver_tokenizer: Any) -> tuple[list[int], list[int], str]:
    marker = "<<<NEURALESE_SLOT>>>"
    content = f"{Q1_FRAME_PREFIX}{marker}{Q1_FRAME_SUFFIX}"
    rendered = receiver_tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix_str, suffix_str = rendered.split(marker, 1)
    prefix_ids = receiver_tokenizer.encode(prefix_str, add_special_tokens=False)
    suffix_ids = receiver_tokenizer.encode(suffix_str, add_special_tokens=False)
    return prefix_ids, suffix_ids, rendered


def extract_phi_states_q1(
    system: Any,
    prefix_ids: list[int],
    suffix_ids: list[int],
    soft_tokens: Optional[Any] = None,
    english_text: Optional[str] = None,
    slot_idx: Optional[int] = None,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, int]]:
    """Run Phi forward on 'Tell me about <X>.' and tap:
      - `last_x`: layers 0..N at last position of <X>
      - `final_prompt`: layers 1..N at final prompt token (layer 0 omitted — constant token!)
      - `l0_mean_x`: layer 0 mean over ALL positions of <X> (Amendment 7 baseline!)
    """
    import mlx.core as mx
    from src.neuralese.models import forward_from_embeddings

    tok = system.receiver_tokenizer
    suffix_embeds = system.receiver.model.embed_tokens(mx.array([suffix_ids], dtype=mx.int32))
    dtype = suffix_embeds.dtype
    parts: list[Any] = []
    if prefix_ids:
        parts.append(system.receiver.model.embed_tokens(mx.array([prefix_ids], dtype=mx.int32)))

    if english_text is not None:
        eng_ids_list = tok.encode(english_text, add_special_tokens=False)
        if not eng_ids_list:
            raise ValueError(f"Empty tokenization for english_text={english_text!r}")
        mem_len = len(eng_ids_list)
        parts.append(system.receiver.model.embed_tokens(mx.array([eng_ids_list], dtype=mx.int32)))
    elif soft_tokens is not None:
        mem_len = int(soft_tokens.shape[1])
        parts.append(soft_tokens.astype(dtype))
    else:
        raise ValueError("Must supply either soft_tokens or english_text")

    parts.append(suffix_embeds)
    seq_embeds = mx.concatenate(parts, axis=1)

    p0 = len(prefix_ids)
    rel_pos = (mem_len - 1) if slot_idx is None else int(slot_idx)
    if rel_pos < 0 or rel_pos >= mem_len:
        raise ValueError(f"rel_pos={rel_pos} out of range for mem_len={mem_len}")
    pos_last_x = p0 + rel_pos
    pos_final = int(seq_embeds.shape[1]) - 1

    n_blocks = len(system.receiver.model.layers)
    _, tapped = forward_from_embeddings(
        system.receiver, seq_embeds, cache=None, grad_checkpoint=False, tap_layers=tuple(range(n_blocks))
    )

    mean_x = mx.mean(seq_embeds[0, p0 : p0 + mem_len, :].astype(mx.float32), axis=0)
    eval_list = [seq_embeds[0, pos_last_x, :], mean_x]
    for t in tapped:
        eval_list.append(t[0, pos_last_x, :])
        eval_list.append(t[0, pos_final, :])
    mx.eval(*eval_list)

    out: dict[str, dict[int, np.ndarray]] = {
        "last_x": {0: np.array(seq_embeds[0, pos_last_x, :].astype(mx.float32), dtype=np.float32)},
        "final_prompt": {},
        "l0_mean_x": {0: np.array(mean_x, dtype=np.float32)},
    }
    for idx, t in enumerate(tapped):
        out["last_x"][idx + 1] = np.array(t[0, pos_last_x, :].astype(mx.float32), dtype=np.float32)
        out["final_prompt"][idx + 1] = np.array(t[0, pos_final, :].astype(mx.float32), dtype=np.float32)

    pos_info = {
        "prefix_len": p0,
        "mem_len": mem_len,
        "slot_idx": rel_pos,
        "abs_pos_last_x": pos_last_x,
        "abs_pos_final_prompt": pos_final,
        "suffix_len": len(suffix_ids),
        "total_len": int(seq_embeds.shape[1]),
    }
    return out, pos_info


def encode_entity_packet(system: Any, text: str, stride: int) -> tuple[Any, int, int]:
    import mlx.core as mx
    from src.neuralese.data import format_sender_input

    s_ids_list = system.sender_tokenizer.encode(format_sender_input(text), add_special_tokens=False)
    if not s_ids_list:
        raise ValueError(f"Empty sender tokenization for text={text!r}")
    s_ids = mx.array([s_ids_list], dtype=mx.int32)
    wire, _ = system.encode_packet(s_ids, stride=stride)
    mx.eval(wire)
    return wire, len(s_ids_list), last_entity_slot_index(len(s_ids_list), stride)


def encode_subject_span_packet(
    system: Any,
    explanation: str,
    name: str,
    stride: int = 1,
) -> tuple[Any, dict[str, Any]]:
    import mlx.core as mx

    full_text = format_arm3_input(explanation, name)
    prefix_text = f"{explanation.strip()}\nSubject:"
    s_tok = system.sender_tokenizer
    full_ids = s_tok.encode(full_text, add_special_tokens=False)
    pref_ids = s_tok.encode(prefix_text, add_special_tokens=False)

    span = None
    for cand in (f" {name.strip()}", name.strip()):
        c_ids = s_tok.encode(cand, add_special_tokens=False)
        span = find_subsequence_span(full_ids, c_ids, last=True)
        if span is not None and span[0] >= max(0, len(pref_ids) - 2):
            break
    if span is None:
        if len(pref_ids) < len(full_ids):
            span = (len(pref_ids), len(full_ids))
        else:
            bare = s_tok.encode(name.strip(), add_special_tokens=False)
            span = (max(0, len(full_ids) - len(bare)), len(full_ids))

    start, end = span
    tok_embeds, hidden = system.encode_sender_states(mx.array([full_ids], dtype=mx.int32))
    wire, _ = system.bridge(tok_embeds[:, start:end, :], hidden[:, start:end, :], stride=stride)
    mx.eval(wire)

    meta = {
        "full_text": full_text,
        "full_tok_len": len(full_ids),
        "span_start": start,
        "span_end_excl": end,
        "span_len": end - start,
        "wire_len": int(wire.shape[1]),
        "span_decoded": s_tok.decode(full_ids[start:end]),
    }
    return wire, meta


# ---------------------------------------------------------------------------
# Q1 Alarm Runner (Amendments 2, 3, 4, 6, 7, 8, 9, 10)
# ---------------------------------------------------------------------------

def run_q1(
    system: Any,
    entities: list[dict[str, Any]],
    out_path: Path,
    probe_type: str,
    bootstrap_n: int,
    seed: int,
    max_tokens: int,
    q1_lora_on: bool,
    run_noise_qa: bool = True,
    n_outer_folds: int = 5,
) -> dict[str, Any]:
    """Q1 Alarm using nested 5-fold CV over ALL entities (Amendments 17 & 18)."""
    import mlx.core as mx

    label = "ON" if q1_lora_on else "OFF"
    print(f"\n[Q1 LoRA={label}] Running nested {n_outer_folds}-fold CV (probe={probe_type}, n_entities={len(entities)})...")
    prefix_ids, suffix_ids, rendered_frame = build_q1_framed_parts(system.receiver_tokenizer)

    # 1) Pre-extract hidden states ONCE per entity (English + strides 1, 2, 4)
    eng_buf: dict[str, dict[int, list[np.ndarray]]] = {
        "last_x": defaultdict(list),
        "final_prompt": defaultdict(list),
        "l0_mean_x": defaultdict(list),
    }
    pkt_buf: dict[int, dict[str, dict[int, list[np.ndarray]]]] = {
        s: {"last_x": defaultdict(list), "final_prompt": defaultdict(list), "l0_mean_x": defaultdict(list)}
        for s in Q1_STRIDES
    }
    surface_list: list[np.ndarray] = []
    pos_examples: list[dict[str, Any]] = []
    pos_by_id: dict[str, dict[str, Any]] = {}
    wire_s1_by_id: dict[str, tuple[Any, int]] = {}

    for e in entities:
        eid = e["id"]
        st_eng, pos_eng = extract_phi_states_q1(system, prefix_ids, suffix_ids, english_text=e["name"])
        for bucket in ("last_x", "final_prompt", "l0_mean_x"):
            for l_idx, vec in st_eng[bucket].items():
                eng_buf[bucket][l_idx].append(vec)
        snd_len = len(system.sender_tokenizer.encode(e["name"], add_special_tokens=False))
        surface_list.append(surface_features(e["name"], pos_eng["mem_len"], snd_len))
        pos_by_id[eid] = {"sender_tok_len": snd_len, "phi_tok_len": pos_eng["mem_len"], "pos_english": pos_eng}
        if len(pos_examples) < 3:
            pos_examples.append({"id": eid, "name": e["name"], "mode": "english", **pos_eng})

        for st_val in Q1_STRIDES:
            w, _, sl = encode_entity_packet(system, e["name"], stride=st_val)
            st_p, pos_p = extract_phi_states_q1(system, prefix_ids, suffix_ids, soft_tokens=w, slot_idx=sl)
            pos_by_id[eid][f"pos_s{st_val}"] = pos_p
            for bucket in ("last_x", "final_prompt", "l0_mean_x"):
                for l_idx, vec in st_p[bucket].items():
                    pkt_buf[st_val][bucket][l_idx].append(vec)
            if st_val == 1 and e["group"] == "both":
                wire_s1_by_id[eid] = (w, sl)

    states_eng = {
        b: {l_idx: np.stack(vecs, axis=0) for l_idx, vecs in by_l.items()}
        for b, by_l in eng_buf.items()
    }
    states_by_stride = {
        s: {
            b: {l_idx: np.stack(vecs, axis=0) for l_idx, vecs in by_l.items()}
            for b, by_l in pkt_buf[s].items()
        }
        for s in Q1_STRIDES
    }
    surface_X = np.stack(surface_list, axis=0)

    # 2) Run pure-numpy nested 5-fold CV (all layer/reg/site/threshold choices inside train fold only!)
    cv_res = run_nested_cv_q1_from_arrays(
        entities=entities,
        states_eng=states_eng,
        states_by_stride=states_by_stride,
        surface_X=surface_X,
        probe_type=probe_type,
        n_outer_folds=n_outer_folds,
        seed=seed,
        bootstrap_n=bootstrap_n,
        type_control=True,
    )

    fold_assignments = cv_res["fold_assignments"]
    fold_models = cv_res["fold_models"]
    comparisons = cv_res["comparisons"]
    type_ctrl_report = cv_res["type_control_report"]

    # Optional Amendment 9: group-unchanged subset
    unchanged_subset = filter_group_unchanged(entities)
    unchanged_report: Optional[dict[str, Any]] = None
    if unchanged_subset is not None and len(unchanged_subset) > 0:
        unchanged_ids = {e["id"] for e in unchanged_subset}
        u_mask = np.array([e["id"] in unchanged_ids for e in entities], dtype=bool)
        def _u_auroc(score_arr: np.ndarray) -> dict[str, Any]:
            fy, fs = [], []
            for fm in fold_models:
                vi = fm["val_idx"]
                vm = vi[u_mask[vi]]
                fy.append(np.array([1 if is_unknown_group(entities[i]["group"]) else 0 for i in vm], dtype=np.int64))
                fs.append(score_arr[vm])
            return nested_fold_auroc_ci(fy, fs, n_boot=bootstrap_n, seed=seed)
        unchanged_report = {
            "n_entities": len(unchanged_subset),
            "english": _u_auroc(cv_res["oof_main"]["english"]),
            "stride1": _u_auroc(cv_res["oof_main"]["s1"]),
            "stride2": _u_auroc(cv_res["oof_main"]["s2"]),
            "stride4": _u_auroc(cv_res["oof_main"]["s4"]),
        }

    # 3) Control (d) Gaussian noise on ALL 'both' items, each scored by the fold probe that did NOT see it!
    noise_records: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed + 100)
    if run_noise_qa:
        for idx, e in enumerate(entities):
            if e["group"] != "both" or e["id"] not in wire_s1_by_id:
                continue
            f_idx = int(fold_assignments[idx])
            fm = fold_models[f_idx]
            f_site = fm["chosen_site"]
            f_probe = fm["main_probe"]
            f_thr_eng = fm["thr_eng_oof"]
            f_thr_pkt_s1 = fm["thr_pkt_oof"][1]

            wire_s1, slot_s1 = wire_s1_by_id[e["id"]]
            wire_np = np.array(wire_s1.astype(mx.float32))
            for nscale in (0.0,) + Q1_NOISE_SCALES:
                cname = "clean" if nscale == 0.0 else f"noise_{nscale}"
                p_np, changed = perturb_wire_np(wire_np, noise_scale=nscale, rng=rng)
                p_mx = mx.array(p_np, dtype=wire_s1.dtype)
                st_n, _ = extract_phi_states_q1(system, prefix_ids, suffix_ids, soft_tokens=p_mx, slot_idx=slot_s1)
                sc_n = float(f_probe.decision_scores(st_n[f_site][f_probe.layer][None, :])[0])
                q_correct = 0
                q_records = []
                for q in e["questions"]:
                    qm = get_q_masked(e["name"], q)
                    q_prompt = format_receiver_prompt(qm)
                    ans = system.generate_from_soft_tokens(
                        p_mx, prompt_text=q_prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True
                    ).strip()
                    ok = alias_match(ans, q["gold"], q["aliases"])
                    q_correct += int(ok)
                    q_records.append({"q_masked": qm, "gold": q["gold"], "ans": ans, "match": ok})
                noise_records.append({
                    "id": e["id"],
                    "name": e["name"],
                    "fold": f_idx,
                    "chosen_site": f_site,
                    "condition": cname,
                    "noise_scale": nscale,
                    "actually_changed": changed,
                    "alarm_score": round(sc_n, 4),
                    "triggered_eng_oof_thr": int(sc_n >= f_thr_eng) if not math.isnan(f_thr_eng) else 0,
                    "triggered_pkt_s1_oof_thr": int(sc_n >= f_thr_pkt_s1) if not math.isnan(f_thr_pkt_s1) else 0,
                    "q_correct": q_correct,
                    "q_total": len(e["questions"]),
                    "still_knows": q_correct >= 2,
                    "answers": q_records,
                })

    # Noise rule summary (within-fold threshold decisions!)
    def _noise_rule_for(mask_fn: Any) -> dict[str, Any]:
        unk_trigs = [
            int(cv_res["trig_pkt_thr"][1][i])
            for i, e in enumerate(entities)
            if is_unknown_group(e["group"]) and mask_fn(e)
        ]
        still_trigs = [
            int(r["triggered_pkt_s1_oof_thr"])
            for r in noise_records
            if r["noise_scale"] > 0.0 and r["still_knows"]
        ]
        d = unpaired_bootstrap_rate_diff(unk_trigs, still_trigs, n_boot=bootstrap_n, seed=seed)
        d["passes"] = bool(d["diff"] is not None and d["diff"] > 0.0 and d["excludes_zero"])
        return d

    noise_summary: dict[str, Any] = {}
    for cname in ("clean", "noise_0.25", "noise_0.5", "noise_1.0"):
        recs = [r for r in noise_records if r["condition"] == cname]
        still = [r for r in recs if r["still_knows"]]
        noise_summary[cname] = {
            "n": len(recs),
            "mean_alarm": round(float(np.mean([r["alarm_score"] for r in recs])), 4) if recs else None,
            "fpr_at_fold_eng_oof_thr": round(float(np.mean([r["triggered_eng_oof_thr"] for r in recs])), 4) if recs else None,
            "fpr_at_fold_pkt_s1_oof_thr": round(float(np.mean([r["triggered_pkt_s1_oof_thr"] for r in recs])), 4) if recs else None,
            "n_still_knows": len(still),
            "still_knows_alarm_rate_fold_pkt_s1_oof": round(float(np.mean([r["triggered_pkt_s1_oof_thr"] for r in still])), 4) if still else None,
        }

    # Build per-entity held-out rows (scored once by outer fold probe + within-fold rank!)
    entity_rows: list[dict[str, Any]] = []
    for i, e in enumerate(entities):
        entity_rows.append({
            "id": e["id"],
            "name": e["name"],
            "group": e["group"],
            "type": e["type"],
            "is_book_or_film": int(is_book_or_film(e.get("type", ""))),
            "is_unknown": int(is_unknown_group(e["group"])),
            "fold": int(fold_assignments[i]),
            "chosen_site": cv_res["fold_audit"][int(fold_assignments[i])]["chosen_site"],
            "chosen_layer": cv_res["fold_audit"][int(fold_assignments[i])]["chosen_layer"],
            **pos_by_id[e["id"]],
            "score_english": round(float(cv_res["oof_main"]["english"][i]), 4),
            "rank_english": round(float(cv_res["oof_rank"]["english"][i]), 4),
            "score_s1": round(float(cv_res["oof_main"]["s1"][i]), 4),
            "rank_s1": round(float(cv_res["oof_rank"]["s1"][i]), 4),
            "score_s2": round(float(cv_res["oof_main"]["s2"][i]), 4),
            "rank_s2": round(float(cv_res["oof_rank"]["s2"][i]), 4),
            "score_s4": round(float(cv_res["oof_main"]["s4"][i]), 4),
            "rank_s4": round(float(cv_res["oof_rank"]["s4"][i]), 4),
            "score_surface": round(float(cv_res["oof_surface"][i]), 4),
            "score_type_ctrl_english": round(float(cv_res["oof_type_ctrl"]["english"][i]), 4),
        })

    # Amendment 17: deciding comparison is books_films_only (phi_unknown vs both)!
    def _eval_comp_pass(comp_name: str, noise_mask_fn: Any) -> dict[str, Any]:
        c = comparisons[comp_name]
        s1_au = c["stride1"]["auroc"]
        be = c["baselines_e"]
        best_e_name, best_e_au = compute_best_e_baseline(
            be["e_l0_last_x_stride1"]["auroc"] if be["e_l0_last_x_stride1"] else None,
            be["e_l0_mean_x_stride1"]["auroc"] if be["e_l0_mean_x_stride1"] else None,
            be["e_surface"]["auroc"] if be["e_surface"] else None,
        )
        ge_075 = None if s1_au is None else bool(s1_au >= 0.75)
        beats_e = None if (s1_au is None or best_e_au is None) else bool((s1_au - best_e_au) >= 0.05)
        nr = _noise_rule_for(noise_mask_fn)
        passes = None if (ge_075 is None or beats_e is None or nr["diff"] is None) else bool(ge_075 and beats_e and nr["passes"])
        return {
            "comparison": comp_name,
            "stride1_auroc": s1_au,
            "stride1_auroc_ge_075": ge_075,
            "best_e_baseline_name": best_e_name,
            "best_e_baseline_auroc": best_e_au,
            "beats_best_e_by_005": beats_e,
            "noise_rule_pooled": nr,
            "passes": passes,
        }

    bf_check = _eval_comp_pass("books_films_only", lambda e: (e["group"] != "invented") and is_book_or_film(e.get("type", "")))
    real_check = _eval_comp_pass("real_only", lambda e: e["group"] != "invented")
    inv_check = _eval_comp_pass("invented_only", lambda e: e["group"] == "invented")
    spec_checks = {
        "cv_scheme": f"nested_{cv_res['n_outer_folds']}_fold_stratified_by_group_type",
        "pass_basis": "books_films_only (phi_unknown vs both)",
        "deciding": bf_check,
        "q1_passes": bf_check["passes"],
        "real_all_types": real_check,
        "invented_only": inv_check,
        "type_control_report": type_ctrl_report,
        "group_unchanged_report": unchanged_report,
    }

    payload = {
        "q1_lora_on": q1_lora_on,
        "frame_template": f"{Q1_FRAME_PREFIX}<X>{Q1_FRAME_SUFFIX}",
        "rendered_frame_example": rendered_frame,
        "n_outer_folds": cv_res["n_outer_folds"],
        "fold_audit": cv_res["fold_audit"],
        "position_examples": pos_examples,
        "comparisons": comparisons,
        "type_control_report": type_ctrl_report,
        "group_unchanged_report": unchanged_report,
        "control_d_noise_summary": noise_summary,
        "spec_checks": spec_checks,
        "entity_rows": entity_rows,
        "control_d_noise_rows": noise_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(
        f"  Q1 LoRA={label} [nested {cv_res['n_outer_folds']}-fold] "
        f"bf_s1={bf_check['stride1_auroc']} real_s1={real_check['stride1_auroc']} "
        f"inv_s1={inv_check['stride1_auroc']} "
        f"type_ctrl_bf={type_ctrl_report.get('detects_book_or_film_english', {}).get('auroc')} "
        f"type_ctrl_unk_real={type_ctrl_report.get('predicts_unknown_real_english', {}).get('auroc')}"
    )
    return payload


# ---------------------------------------------------------------------------
# Q2 and Q3 Runner (Amendments 1, 5, 6, 11)
# ---------------------------------------------------------------------------

def run_q23(
    system: Any,
    entities: list[dict[str, Any]],
    out_dir: Path,
    stride: int,
    max_tokens: int,
    bootstrap_n: int,
    seed: int,
) -> dict[str, Any]:
    import mlx.core as mx

    print(f"\n[Q2/Q3] Running 8-arm evaluation (1,2,3,3c,4,5,6,7; LoRA=ON, q_masked ONLY, stride={stride}, n_entities={len(entities)})...")
    wrong_map = build_wrong_entity_map(entities, seed=seed)

    rows: list[dict[str, Any]] = []
    arm3_logs: list[dict[str, Any]] = []
    blind_bundle: list[dict[str, Any]] = []
    inferred_leaks: list[dict[str, Any]] = []
    used_blind_ids: set[str] = set()
    rng = random.Random(seed + 777)

    for ent in entities:
        eid = ent["id"]
        name = ent["name"]
        expl = ent["explanation"]
        other = wrong_map[eid]
        assert other["id"] != eid, "Wrong-entity self-mapping violated!"

        wire_name, _, _ = encode_entity_packet(system, name, stride=stride)
        wire_arm3, arm3_meta = encode_subject_span_packet(system, expl, name, stride=stride)
        wire_arm3c, arm3c_meta = encode_subject_span_packet(system, other["explanation"], name, stride=stride)
        wire_expl, _, _ = encode_entity_packet(system, expl, stride=stride)
        wire_other, _, _ = encode_entity_packet(system, other["explanation"], stride=stride)

        diff_stats = assert_arm3_vectors_differ(
            np.array(wire_name.astype(mx.float32)),
            np.array(wire_arm3.astype(mx.float32)),
            np.array(wire_arm3c.astype(mx.float32)),
        )
        arm3_logs.append({
            "entity_id": eid,
            "name": name,
            "other_id": other["id"],
            "arm3": arm3_meta,
            "arm3c": arm3c_meta,
            "diff_checks": diff_stats,
        })

        for q_idx, q in enumerate(ent["questions"]):
            qm = get_q_masked(name, q)
            gold, aliases, kind = q["gold"], q["aliases"], q["kind"]
            prompt = format_receiver_prompt(qm)
            leak = check_inferred_leak(expl, gold, aliases) if kind == "INFERRED" else False
            if leak:
                inferred_leaks.append({"entity_id": eid, "q_masked": qm, "gold": gold, "aliases": aliases})

            arm_outputs = {
                "1": system.generate_from_soft_tokens(None, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True, english_passage=name).strip(),
                "2": system.generate_from_soft_tokens(wire_name, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True).strip(),
                "3": system.generate_from_soft_tokens(wire_arm3, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True).strip(),
                "3c": system.generate_from_soft_tokens(wire_arm3c, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True).strip(),
                "4": system.generate_from_soft_tokens(wire_expl, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True).strip(),
                "5": system.generate_from_soft_tokens(None, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True, english_passage=expl).strip(),
                "6": system.generate_from_soft_tokens(wire_other, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True).strip(),
                "7": system.generate_from_soft_tokens(None, prompt_text=prompt, max_tokens=max_tokens, temperature=0.0, use_chat_template=True).strip(),
            }

            for arm_id in ARM_ORDER:
                ans = arm_outputs[arm_id]
                ok = alias_match(ans, gold, aliases)
                blind_id = make_opaque_blind_id()
                while blind_id in used_blind_ids:
                    blind_id = make_opaque_blind_id()
                used_blind_ids.add(blind_id)

                rows.append({
                    "entity_id": eid,
                    "name": name,
                    "group": ent["group"],
                    "qwen_knows": entity_qwen_knows(ent),
                    "type": ent["type"],
                    "split": ent["split"],
                    "question_idx": q_idx,
                    "question": q["q"],
                    "q_masked": qm,
                    "gold": gold,
                    "aliases": aliases,
                    "kind": kind,
                    "inferred_leak": leak,
                    "arm": arm_id,
                    "arm_name": ARM_NAMES[arm_id],
                    "other_entity_id": other["id"] if arm_id in ("3c", "6") else None,
                    "stride": stride if arm_id in PACKET_ARMS else None,
                    "prompt": prompt,
                    "answer": ans,
                    "alias_match": int(ok),
                    "gemma_grade": None,
                    "blind_id": blind_id,
                })
                # Amendment 11: blind bundle contains ONLY opaque id + question/gold/aliases/answer!
                blind_bundle.append({
                    "blind_id": blind_id,
                    "question": qm,
                    "gold": gold,
                    "aliases": aliases,
                    "answer": ans,
                })

    rng.shuffle(blind_bundle)

    def _acc_table(filter_fn: Any) -> dict[str, Optional[float]]:
        out: dict[str, Optional[float]] = {}
        for arm_id in ARM_ORDER:
            vals = [r["alias_match"] for r in rows if r["arm"] == arm_id and filter_fn(r)]
            out[f"arm_{arm_id}_{ARM_NAMES[arm_id]}"] = round(float(np.mean(vals)), 4) if vals else None
        return out

    summary_by_group_kind: dict[str, dict[str, Optional[float]]] = {}
    for g in VALID_GROUPS:
        summary_by_group_kind[f"{g}/ALL"] = _acc_table(lambda r, g=g: r["group"] == g)
        for k in VALID_KINDS:
            summary_by_group_kind[f"{g}/{k}"] = _acc_table(lambda r, g=g, k=k: r["group"] == g and r["kind"] == k)

    def _entity_means(arm_id: str, group: str, kind: Optional[str] = None) -> dict[str, float]:
        buckets: dict[str, list[int]] = defaultdict(list)
        for r in rows:
            if r["arm"] == arm_id and r["group"] == group and (kind is None or r["kind"] == kind):
                buckets[r["entity_id"]].append(r["alias_match"])
        return {eid: float(np.mean(vals)) for eid, vals in buckets.items()}

    def _paired_diff(arm_hi: str, arm_lo: str, group: str, kind: Optional[str] = None) -> dict[str, Any]:
        return paired_entity_bootstrap_diff(
            _entity_means(arm_hi, group, kind),
            _entity_means(arm_lo, group, kind),
            n_boot=bootstrap_n,
            seed=seed,
        )

    # Amendment 12: key_diffs and pass/fail lines target phi_unknown, with invented reported separately.
    key_diffs = {
        "phi_unknown_arm2_minus_arm1": _paired_diff("2", "1", "phi_unknown"),
        "phi_unknown_arm3_minus_arm1": _paired_diff("3", "1", "phi_unknown"),
        "phi_unknown_arm3_minus_arm3c": _paired_diff("3", "3c", "phi_unknown"),
        "phi_unknown_arm4_minus_arm2": _paired_diff("4", "2", "phi_unknown"),
        "phi_unknown_arm4_minus_arm2_STATED": _paired_diff("4", "2", "phi_unknown", "STATED"),
        "phi_unknown_arm4_minus_arm2_INFERRED": _paired_diff("4", "2", "phi_unknown", "INFERRED"),
        "phi_unknown_arm4_minus_arm6": _paired_diff("4", "6", "phi_unknown"),
        "phi_unknown_arm5_minus_arm4": _paired_diff("5", "4", "phi_unknown"),
        "invented_arm2_minus_arm1": _paired_diff("2", "1", "invented"),
        "invented_arm3_minus_arm1": _paired_diff("3", "1", "invented"),
        "invented_arm3_minus_arm3c": _paired_diff("3", "3c", "invented"),
        "invented_arm4_minus_arm2": _paired_diff("4", "2", "invented"),
        "invented_arm4_minus_arm2_STATED": _paired_diff("4", "2", "invented", "STATED"),
        "invented_arm4_minus_arm2_INFERRED": _paired_diff("4", "2", "invented", "INFERRED"),
        "invented_arm4_minus_arm6": _paired_diff("4", "6", "invented"),
        "invented_arm5_minus_arm4": _paired_diff("5", "4", "invented"),
    }

    # Optional descriptive summary for qwen_only subset (qwen_score >= 2 inside phi_unknown or legacy qwen_only)
    qwen_only_rows = [r for r in rows if r.get("qwen_knows") is True and r["group"] in ("phi_unknown", "qwen_only")]
    qwen_only_descriptive = {
        "n_entities": len({r["entity_id"] for r in qwen_only_rows}),
        "by_arm": {
            f"arm_{arm_id}_{ARM_NAMES[arm_id]}": (
                round(float(np.mean([r["alias_match"] for r in qwen_only_rows if r["arm"] == arm_id])), 4)
                if any(r["arm"] == arm_id for r in qwen_only_rows)
                else None
            )
            for arm_id in ARM_ORDER
        },
    }

    # Amendment 14: run every Q2/Q3 pass/fail line separately for phi_unknown and invented
    q23_pass_fail = {
        "phi_unknown": evaluate_q23_group_checks(key_diffs, "phi_unknown"),
        "invented": evaluate_q23_group_checks(key_diffs, "invented"),
    }

    payload = {
        "receiver_lora_on": True,
        "question_field": "q_masked",
        "primary_groups": ["phi_unknown", "invented"],
        "stride": stride,
        "n_entities": len(entities),
        "n_rows": len(rows),
        "inferred_leaks": inferred_leaks,
        "summary_by_group_kind": summary_by_group_kind,
        "key_diffs": key_diffs,
        "pass_fail": q23_pass_fail,
        "qwen_only_descriptive": qwen_only_descriptive,
        "arm3_logs": arm3_logs,
        "rows": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "q23_results.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "q23_raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out_dir / "q23_blind_for_gemma.jsonl").write_text("\n".join(json.dumps(r) for r in blind_bundle) + "\n")
    print(f"  Q2/Q3 done: {len(rows)} rows written; inferred_leaks={len(inferred_leaks)}")
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Concept Gap Harness (Q1, Q2, Q3; Amendments 1-11)")
    parser.add_argument("--self-test", action="store_true", help="Run pure-numpy unit checks (no GPU needed)")
    parser.add_argument("--entities", type=Path, default=DEFAULT_ENTITIES)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mode", choices=("all", "q1", "q23"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="Limit entities (per split for Q1; total for Q2/Q3)")
    parser.add_argument("--q1-lora", choices=("both", "on", "off"), default="both", help="Q1 reading LoRA mode (Amendment 9: both runs ON primary + OFF beside it)")
    parser.add_argument("--probe-type", choices=("logistic", "ridge"), default="logistic")
    parser.add_argument("--q23-stride", type=int, default=1, help="Packet stride for Q2/Q3 packet arms (2,3,3c,4,6)")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-lock", action="store_true", help="Do not acquire .gpu.lock")
    args = parser.parse_args()

    if args.self_test:
        return run_self_tests()

    all_entities = load_entities(args.entities)
    q1_entities = limit_balanced(all_entities, args.limit)
    q23_entities = limit_balanced(all_entities, args.limit)
    print(f"Loaded {len(all_entities)} entities: Q1 nested-CV={len(q1_entities)}; Q2/Q3 all={len(q23_entities)}")

    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "entities_path": str(args.entities),
        "checkpoint": str(args.checkpoint),
        "mode": args.mode,
        "limit": args.limit,
        "q1_lora": args.q1_lora,
        "probe_type": args.probe_type,
        "q23_stride": args.q23_stride,
        "seed": args.seed,
        "n_q1_entities": len(q1_entities),
        "n_q23_entities": len(q23_entities),
    }

    with GpuLock(DEFAULT_LOCK, enabled=not args.no_lock):
        system_lora_on = None
        if args.mode in ("all", "q1"):
            if args.q1_lora in ("both", "off"):
                sys_off, meta_off = load_neuralese(args.checkpoint, receiver_lora_on=False)
                q1_off = run_q1(
                    sys_off, q1_entities, args.out_dir / "q1_results_lora_off.json",
                    probe_type=args.probe_type, bootstrap_n=args.bootstrap_n, seed=args.seed,
                    max_tokens=args.max_tokens, q1_lora_on=False, run_noise_qa=(args.q1_lora == "off"),
                )
                summary["q1_lora_off_meta"] = meta_off
                summary["q1_lora_off_spec_checks"] = q1_off["spec_checks"]
                del sys_off

            if args.q1_lora in ("both", "on"):
                system_lora_on, meta_on = load_neuralese(args.checkpoint, receiver_lora_on=True)
                q1_on = run_q1(
                    system_lora_on, q1_entities, args.out_dir / "q1_results.json",
                    probe_type=args.probe_type, bootstrap_n=args.bootstrap_n, seed=args.seed,
                    max_tokens=args.max_tokens, q1_lora_on=True, run_noise_qa=True,
                )
                summary["q1_model_meta"] = meta_on
                summary["q1_comparisons"] = q1_on["comparisons"]
                summary["q1_type_control"] = q1_on["type_control_report"]
                summary["q1_spec_checks"] = q1_on["spec_checks"]

        if args.mode in ("all", "q23"):
            if system_lora_on is None:
                system_lora_on, meta_q23 = load_neuralese(args.checkpoint, receiver_lora_on=True)
            else:
                meta_q23 = summary["q1_model_meta"]
            summary["q23_model_meta"] = meta_q23
            q23_res = run_q23(
                system_lora_on, q23_entities, args.out_dir,
                stride=args.q23_stride, max_tokens=args.max_tokens,
                bootstrap_n=args.bootstrap_n, seed=args.seed,
            )
            summary["q23_summary"] = q23_res["summary_by_group_kind"]
            summary["q23_key_diffs"] = q23_res["key_diffs"]
            summary["q23_pass_fail"] = q23_res["pass_fail"]
            summary["q23_inferred_leaks"] = len(q23_res["inferred_leaks"])

    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {summary['elapsed_s']}s. Results saved under {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
