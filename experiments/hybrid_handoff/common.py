"""Shared utilities for Experiment 2 (`experiments/hybrid_handoff/`).

Pure CPU except `gpu_lock()` / MLX memory helpers.
Enforces strict split isolation, locked SHA-256 verification, atomic mkdir/rmdir
GPU lock compatibility with `experiments/concept_gap/.gpu.lock`, and hard
memory caps (cache=2 GiB, mem=18 GiB, RSS<20 GB).
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import re
import resource
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parents[1]
GPU_LOCK = HERE.parent / "concept_gap" / ".gpu.lock"

QWEN_ID = "Qwen/Qwen3-4B-Instruct-2507"
PHI_ID = "microsoft/Phi-4-mini-instruct"
ROSETTA_CACHE = ROOT_DIR / "checkpoints" / "rosetta_qwen3_phi4.npz"
PHASE2B_CKPT = ROOT_DIR / "checkpoints" / "phase2b_full" / "best"

FLAG_NAMES = (
    "flag_intent_escalate",
    "flag_policy_risk",
    "flag_urgency",
    "flag_contradiction",
)

MLX_CACHE_LIMIT_BYTES = 2 * 1024**3
MLX_MEMORY_LIMIT_BYTES = 18 * 1024**3
RSS_HARD_LIMIT_BYTES = 20 * 1024**3
MAX_CHUNK_SECONDS_DEFAULT = 780  # 13 min, strictly <= 15 min cap

SUMMARY_PROMPT_16 = (
    "Summarize all key facts, entity states, final decisions, risks, urgency, and any contradictions "
    "in at most 12 words.\nText:\n{passage}\nSummary:"
)
SUMMARY_PROMPT_64 = (
    "Summarize concisely (under 50 words): state which entity received the final decision, "
    "its status and active amount, key facts, urgency, compliance risks, and any contradictions.\n"
    "Text:\n{passage}\nSummary:"
)
FLAGS_PROMPT = (
    "Output ONLY a JSON object with 4 binary integer flags (0 or 1):\n"
    '{{"flag_intent_escalate":0|1,"flag_policy_risk":0|1,"flag_urgency":0|1,"flag_contradiction":0|1}}\n'
    "Text:\n{passage}\nJSON:"
)

NUMW = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
COMMON = set(
    "can are and may per was all for not but has had its his her him she who how why you our out "
    "any one now new old see say get got let put end men man air sea war art ion age this that "
    "with from they them then than have been were will would there their which what when where".split()
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_splits_locked() -> dict[str, Any]:
    meta = json.loads((HERE / "splits.json").read_text())
    for fname, info in meta["files"].items():
        actual = sha256_file(HERE / fname)
        assert actual == info["sha256"], f"SHA mismatch for {fname}: {actual} != {info['sha256']}"
    return meta


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_real_qa(splits: tuple[str, ...]) -> list[dict[str, Any]]:
    verify_splits_locked()
    want = set(splits)
    rows = [dict(r, task="real_qa") for r in load_jsonl(HERE / "data_real_qa.jsonl") if r["split"] in want]
    return rows


def load_handoff_mt(splits: tuple[str, ...]) -> list[dict[str, Any]]:
    verify_splits_locked()
    want = set(splits)
    rows = [dict(r, task="handoff_mt") for r in load_jsonl(HERE / "data_handoff_mt.jsonl") if r["split"] in want]
    return rows


def load_ood_hand() -> list[dict[str, Any]]:
    verify_splits_locked()
    return [dict(r, task="ood_hand") for r in load_jsonl(HERE / "data_wiretap_ood_hand.jsonl")]


def assert_val_only(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        assert r["split"] == "val", f"STAGE 0 LEAK: forbidden split {r['split']} for {r['id']}"


def assert_train_only(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        assert r["split"] == "train", f"SMOKE LEAK: forbidden split {r['split']} for {r['id']}"


def set_mlx_limits(mx) -> None:
    mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
    mx.set_memory_limit(MLX_MEMORY_LIMIT_BYTES)


def get_rss_gb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1e9


def check_mem(mx, label: str = "", log: bool = False) -> dict[str, float]:
    active = float(mx.get_active_memory()) / 1e9
    cache = float(mx.get_cache_memory()) / 1e9
    peak = float(mx.get_peak_memory()) / 1e9
    rss_max = get_rss_gb()
    if log:
        print(
            f"[mem {label}] active={active:.2f}GB cache={cache:.2f}GB "
            f"peak={peak:.2f}GB ru_maxrss={rss_max:.2f}GB",
            flush=True,
        )
    if rss_max >= RSS_HARD_LIMIT_BYTES / 1e9:
        raise MemoryError(f"RSS HARD STOP ({label}): ru_maxrss={rss_max:.2f}GB >= 20.0GB")
    return {"active_gb": round(active, 3), "cache_gb": round(cache, 3), "peak_gb": round(peak, 3), "rss_max_gb": round(rss_max, 3)}


@contextlib.contextmanager
def gpu_lock(label: str = "hybrid", poll_s: float = 5.0):
    """Atomic mkdir/rmdir lock on shared `experiments/concept_gap/.gpu.lock` (empty dir)."""
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    t_wait0 = time.perf_counter()
    waited = False
    while True:
        try:
            os.mkdir(GPU_LOCK)
            break
        except FileExistsError:
            if not waited:
                print(f"[{label}] Waiting for GPU lock {GPU_LOCK} ...", flush=True)
                waited = True
            time.sleep(poll_s)
    wait_s = time.perf_counter() - t_wait0
    t_hold0 = time.perf_counter()
    print(f"[{label}] Acquired GPU lock (wait={wait_s:.1f}s)", flush=True)
    try:
        yield {"lock_wait_s": wait_s, "hold_start": t_hold0}
    finally:
        hold_s = time.perf_counter() - t_hold0
        try:
            os.rmdir(GPU_LOCK)
        except OSError as exc:
            print(f"[{label}] WARNING: failed to rmdir {GPU_LOCK}: {exc}", flush=True)
        print(f"[{label}] Released GPU lock (hold={hold_s:.1f}s)", flush=True)


def norm_words(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return [NUMW.get(w, w) for w in re.findall(r"\w+", s) if w not in ("a", "an", "the")]


def exact_only(g: list[str]) -> bool:
    return len(g) == 1 and not g[0].isdigit() and (len(g[0]) <= 2 or g[0] in COMMON)


def match(ans: str, golds: list[str]) -> int:
    """Whole-word grading (matches pred_residual/common.py) + strict money/label handling."""
    a = norm_words(ans)
    if not a:
        return 0
    for g in map(norm_words, golds):
        if not g:
            continue
        if exact_only(g):
            if a == g:
                return 1
            continue
        # Special guard for mutually exclusive status labels (`compliant` vs `noncompliant`,
        # `approved` vs `rejected` vs `conditional`)
        if len(g) == 1 and g[0] in {"compliant", "noncompliant", "approved", "rejected", "conditional"}:
            if g[0] == a[0]:
                return 1
            if g[0] in a and not any(other in a for other in ({"compliant", "noncompliant"} if g[0] in {"compliant", "noncompliant"} else {"approved", "rejected", "conditional"}) if other != g[0]):
                return 1
            continue
        if any(a[i:i + len(g)] == g for i in range(len(a) - len(g) + 1)):
            return 1
        c = sum(min(a.count(w), g.count(w)) for w in set(g))
        f1 = 2 * c / (len(a) + len(g))
        if f1 >= 0.6 and all(w in a for w in g if re.search(r"\d", w)):
            return 1
    return 0


def squad_f1(ans: str, golds: list[str]) -> float:
    a = norm_words(ans)
    if not a:
        return 0.0
    best = 0.0
    for g in map(norm_words, golds):
        if not g:
            continue
        c = sum(min(a.count(w), g.count(w)) for w in set(g))
        if c == 0:
            continue
        best = max(best, 2 * c / (len(a) + len(g)))
    return float(best)


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diffs = pos[:, None] - neg[None, :]
    return float(np.mean((diffs > 0).astype(np.float64) + 0.5 * (diffs == 0).astype(np.float64)))


def cluster_bootstrap_ci(
    vals: np.ndarray | list[float],
    clusters: list[str],
    alpha: float = 0.05,
    B: int = 4000,
    seed: int = 20261226,
) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    nc = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    means = np.empty(B, dtype=np.float64)
    for b in range(B):
        wc = np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(np.float64)
        w = wc[inv]
        means[b] = (w * arr).sum() / w.sum()
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    return [float(arr.mean()), float(np.percentile(means, lo_q)), float(np.percentile(means, hi_q))]


def build_phi_chat_parts(tok: Any, prompt: str) -> tuple[list[int], list[int], int]:
    """Split Phi-4 chat template around the latent memory slot."""
    marker = "<<<HYBRID_SLOT>>>"
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": f"{marker}\n{prompt}"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix_str, suffix_str = rendered.split(marker, 1)
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tok.encode(suffix_str, add_special_tokens=False)
    end_ids = tok.encode("<|end|>", add_special_tokens=False)
    if len(end_ids) == 1:
        stop_id = int(end_ids[0])
    else:
        eos = getattr(tok, "eos_token_id", 0)
        stop_id = int(eos[0] if isinstance(eos, (list, tuple)) else eos)
    return prefix_ids, suffix_ids, stop_id


def build_question_prompt(question: str, entities_str: str | None = None, text_context: str | None = None) -> str:
    """Unified question prompt format shared across every arm."""
    parts: list[str] = []
    if text_context is not None:
        parts.append(f"Context:\n{text_context.strip()}")
    if entities_str is not None:
        parts.append(entities_str.strip())
    parts.append(f"Answer concisely with just the short answer, no explanation.\nQuestion: {question.strip()}")
    return "\n\n".join(parts)


def make_summary_dict(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def make_eval_qa_prompt(row: dict[str, Any], arm: str, summary_text: str = "") -> tuple[str, bool]:
    """Return `(prompt_text, uses_soft_slot)` for any baseline or hybrid arm."""
    q = row["question"]
    ent = row["entities_str"]
    ent_ctx = row.get("entities_ctx_str", ent)
    if arm in ("full_text_base", "full_text_lora"):
        return build_question_prompt(q, text_context=row["passage"]), False
    if arm == "no_context_base":
        return build_question_prompt(q), False
    if arm in ("entities_only_base", "entities_only_lora"):
        return build_question_prompt(q, entities_str=ent), False
    if arm == "entities_ctx_base":
        return build_question_prompt(q, entities_str=ent_ctx), False
    if arm in ("qwen_summary_16", "qwen_summary_64"):
        return build_question_prompt(q, text_context=summary_text), False
    if arm in ("qwen_summary_16_ent", "qwen_summary_64_ent", "qwen_summary_64_ent_lora"):
        return build_question_prompt(q, entities_str=ent, text_context=summary_text), False
    if arm.startswith("hybrid_no_ent") or arm.startswith("frozen_rosetta_no_ent") or arm == "phase2b_strided_s4_no_ent":
        return build_question_prompt(q), True
    # All hybrid / shuffled / random / frozen+ent arms share the exact same prompt!
    return build_question_prompt(q, entities_str=ent), True
