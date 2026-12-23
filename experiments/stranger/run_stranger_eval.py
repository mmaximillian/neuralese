"""Experiment A: Zero-Vocab Stranger Hub — Closed-Form Hub Alignment & Generative Eval.

Strictly implements experiments/stranger/SPEC.md:
  - Strict API firewall: all Hub fitting functions accept ONLY float matrices (zero vocab access).
  - Evaluates H1 (Linear Spectral Hub), H2 (Moschella Relative Representations),
    H3 (Cross-Lingual EN->ES Zero-Lexical-Overlap Hub), Floor 0 (Blind), Floor 1 (Random Map),
    Ceiling 1 (Direct Pairwise Sentence-Calibrated), Ceiling 2 (Subword Rosetta),
    and Ceiling 3 (Plain English Oracle).
  - Loads ONLY ONE receiver LLM at a time (peak RAM <= 18 GB), using experiments/stranger/.gpu.lock.
  - Reports 95% bootstrap CIs (2,000 resamples) and evaluates every pre-committed Pass/Fail criterion.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import re
import time
from typing import Any, Iterator

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
CACHE_DIR = EXP_DIR / "cache"
RESULTS_DIR = EXP_DIR / "results"
LOCK_DIR = EXP_DIR / ".gpu.lock"

MODEL_PATHS: dict[str, str] = {
    "qwen3": "Qwen/Qwen3-4B-Instruct-2507",
    "phi4": "microsoft/Phi-4-mini-instruct",
    "llama31": "/Users/guyma/code/curiosities/uor/vendor/meta-llama-3.1-8b-instruct",
}


@contextmanager
def gpu_lock(timeout_s: float = 600.0) -> Iterator[None]:
    t0 = time.perf_counter()
    while True:
        try:
            LOCK_DIR.mkdir(parents=False, exist_ok=False)
            break
        except FileExistsError:
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError(f"Timed out waiting for {LOCK_DIR}")
            time.sleep(2.0)
    try:
        yield
    finally:
        try:
            LOCK_DIR.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Metrics & Bootstrap CIs (pure NumPy, zero external dependencies)
# ---------------------------------------------------------------------------

def _norm_text(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def token_f1(pred: str, gold: str) -> float:
    p_toks, g_toks = _norm_text(pred), _norm_text(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num = sum(common.values())
    if num == 0:
        return 0.0
    prec = num / len(p_toks)
    rec = num / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def best_f1(pred: str, golds: list[str]) -> float:
    return max((token_f1(pred, g) for g in golds), default=0.0)


def any_contains(pred: str, golds: list[str]) -> float:
    p = " ".join(_norm_text(pred))
    for g in golds:
        gn = " ".join(_norm_text(g))
        if gn and gn in p:
            return 1.0
    return 0.0


def rouge_l_f1(pred: str, gold: str) -> float:
    a, b = _norm_text(pred), _norm_text(gold)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if tok_a == tok_b else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(a), lcs / len(b)
    return 2.0 * prec * rec / (prec + rec)


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 123) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "lo": round(float(np.percentile(means, 2.5)), 4),
        "hi": round(float(np.percentile(means, 97.5)), 4),
    }


def bootstrap_diff_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 123) -> dict[str, float]:
    diff = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "diff": round(float(diff.mean()), 4),
        "lo": round(float(np.percentile(means, 2.5)), 4),
        "hi": round(float(np.percentile(means, 97.5)), 4),
    }


def bootstrap_ratio_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 123) -> dict[str, float]:
    """Paired bootstrap CI for retention ratio mean(a) / mean(b)."""
    arr_a = np.array(a, dtype=np.float64)
    arr_b = np.array(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr_a), size=(n_boot, len(arr_a)))
    ratios = arr_a[idx].mean(axis=1) / np.maximum(arr_b[idx].mean(axis=1), 1e-6)
    pt = float(arr_a.mean() / max(float(arr_b.mean()), 1e-6))
    return {
        "ratio": round(pt, 4),
        "lo": round(float(np.percentile(ratios, 2.5)), 4),
        "hi": round(float(np.percentile(ratios, 97.5)), 4),
    }


def _answer_word_seen_flags(qa_items: list[dict[str, Any]], cal_sentences: list[str]) -> list[bool]:
    """True if ALL content words (len>=4) in the gold answer appeared in calibration."""
    cal_vocab: set[str] = set()
    for s in cal_sentences:
        cal_vocab.update(re.findall(r"[a-z0-9]+", s.lower()))
    flags: list[bool] = []
    for item in qa_items:
        words = [w for w in re.findall(r"[a-z0-9]+", item["answer"].lower()) if len(w) >= 4]
        if not words:
            words = re.findall(r"[a-z0-9]+", item["answer"].lower())
        flags.append(all(w in cal_vocab for w in words))
    return flags


# ---------------------------------------------------------------------------
# Strict Zero-Vocab Hub Algebra (ONLY float matrices accepted — zero vocab!)
# ---------------------------------------------------------------------------

def _ridge_solve(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """Exact primal/dual Ridge solve W = argmin ||XW - Y||^2 + lam ||W||^2."""
    n, d = X.shape
    X64 = X.astype(np.float64)
    Y64 = Y.astype(np.float64)
    if n >= d:
        A = X64.T @ X64 + lam * np.eye(d, dtype=np.float64)
        W = np.linalg.solve(A, X64.T @ Y64)
    else:
        K = X64 @ X64.T + lam * np.eye(n, dtype=np.float64)
        W = X64.T @ np.linalg.solve(K, Y64)
    return W.astype(np.float32)


def _select_ridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    lambdas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> tuple[np.ndarray, float, float]:
    """Select Ridge lambda strictly on calibration validation split (never test!)."""
    best_w, best_lam, best_cos = None, lambdas[0], -2.0
    Yv_n = Y_val / (np.linalg.norm(Y_val, axis=-1, keepdims=True) + 1e-8)
    for lam in lambdas:
        W = _ridge_solve(X_tr, Y_tr, lam)
        pred = X_val @ W
        pn = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
        cos = float(np.mean(np.sum(pn * Yv_n, axis=-1)))
        if cos > best_cos:
            best_cos = cos
            best_w = W
            best_lam = lam
    assert best_w is not None
    return best_w, best_lam, best_cos


def fit_spectral_hub(
    X_a_tr: np.ndarray,
    X_b_tr: np.ndarray,
    X_a_val: np.ndarray,
    X_b_val: np.ndarray,
    max_rank: int = 2048,
) -> dict[str, Any]:
    """Build Frozen Spectral Hub strictly from Members {A, B} ONLY (Stranger C unseen!)."""
    M = X_a_tr.shape[0]
    mu_a = X_a_tr.mean(axis=0, keepdims=True)
    mu_b = X_b_tr.mean(axis=0, keepdims=True)
    Ac = X_a_tr - mu_a
    Bc = X_b_tr - mu_b

    # Joint SVD of [Ac, Bc] gives canonical shared coordinate system Z_hub
    J = np.concatenate([Ac, Bc], axis=1).astype(np.float64)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    r = min(max_rank, len(S))
    Z_tr = (U[:, :r] * S[:r]).astype(np.float32)

    # Project cal_val onto the exact same frozen Hub coordinates via Vt[:r]
    J_val = np.concatenate([X_a_val - mu_a, X_b_val - mu_b], axis=1).astype(np.float64)
    Z_val = (J_val @ Vt[:r].T).astype(np.float32)

    return {"Z_tr": Z_tr, "Z_val": Z_val, "rank": r}


def fit_model_to_frozen_hub(
    X_tr: np.ndarray,
    X_val: np.ndarray,
    hub: dict[str, Any],
) -> dict[str, Any]:
    """Independently fit ONE model's encoder (m -> Hub) & decoder (Hub -> m) against frozen Hub."""
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu
    Xc_val = X_val - mu
    W_to_hub, lam_in, cos_in = _select_ridge(Xc_tr, hub["Z_tr"], Xc_val, hub["Z_val"])
    W_from_hub, lam_out, cos_out = _select_ridge(hub["Z_tr"], Xc_tr, hub["Z_val"], Xc_val)
    return {
        "mu": mu.astype(np.float32),
        "W_to_hub": W_to_hub,
        "W_from_hub": W_from_hub,
        "lam_in": lam_in,
        "lam_out": lam_out,
        "cal_val_cos_in": round(cos_in, 4),
        "cal_val_cos_out": round(cos_out, 4),
    }


def compose_hub_map(src_adapter: dict[str, Any], dst_adapter: dict[str, Any]) -> dict[str, Any]:
    """Compose A -> Hub -> C strictly from independent adapters (zero pairwise training!)."""
    W_comp = (src_adapter["W_to_hub"] @ dst_adapter["W_from_hub"]).astype(np.float32)
    return {
        "kind": "linear",
        "mu_src": src_adapter["mu"],
        "mu_dst": dst_adapter["mu"],
        "W": W_comp,
    }


def fit_relative_hub_map(
    X_src_tr: np.ndarray,
    X_src_val: np.ndarray,
    X_dst_tr: np.ndarray,
    X_dst_val: np.ndarray,
    max_anchors: int = 1024,
) -> dict[str, Any]:
    """Arm H2: Moschella Relative Representations (arXiv:2209.15430) + Inverse Relative Projection.

    Sender encodes any vector ONLY as cosine similarities to K shared anchor sentences.
    Receiver fits its own inverse map from its OWN relative coordinates R_dst -> X_dst alone!
    """
    mu_src = X_src_tr.mean(axis=0, keepdims=True)
    mu_dst = X_dst_tr.mean(axis=0, keepdims=True)
    S_tr = X_src_tr - mu_src
    D_tr = X_dst_tr - mu_dst
    D_val = X_dst_val - mu_dst

    K = min(max_anchors, S_tr.shape[0])
    A_src = S_tr[:K] / (np.linalg.norm(S_tr[:K], axis=-1, keepdims=True) + 1e-8)
    A_dst = D_tr[:K] / (np.linalg.norm(D_tr[:K], axis=-1, keepdims=True) + 1e-8)

    # Receiver computes ONLY its own relative coordinates R_dst
    D_tr_u = D_tr / (np.linalg.norm(D_tr, axis=-1, keepdims=True) + 1e-8)
    D_val_u = D_val / (np.linalg.norm(D_val, axis=-1, keepdims=True) + 1e-8)
    R_dst_tr = (D_tr_u @ A_dst.T).astype(np.float32)
    R_dst_val = (D_val_u @ A_dst.T).astype(np.float32)

    W_inv_dst, lam, cos_self = _select_ridge(R_dst_tr, D_tr, R_dst_val, D_val)
    return {
        "kind": "relative",
        "mu_src": mu_src.astype(np.float32),
        "mu_dst": mu_dst.astype(np.float32),
        "A_src": A_src.astype(np.float32),
        "W_inv_dst": W_inv_dst,
        "K": K,
        "lam": lam,
        "dst_self_cos": round(cos_self, 4),
    }


def fit_direct_pairwise(
    X_src_tr: np.ndarray,
    X_src_val: np.ndarray,
    X_dst_tr: np.ndarray,
    X_dst_val: np.ndarray,
) -> dict[str, Any]:
    """Ceiling 1: Direct pairwise sentence-calibrated Ridge map A -> C (measures Hub Tax)."""
    mu_src = X_src_tr.mean(axis=0, keepdims=True)
    mu_dst = X_dst_tr.mean(axis=0, keepdims=True)
    W, lam, cos_val = _select_ridge(X_src_tr - mu_src, X_dst_tr - mu_dst, X_src_val - mu_src, X_dst_val - mu_dst)
    return {
        "kind": "linear",
        "mu_src": mu_src.astype(np.float32),
        "mu_dst": mu_dst.astype(np.float32),
        "W": W,
        "lam": lam,
        "cal_val_cos": round(cos_val, 4),
    }


def make_random_map(d_src: int, d_dst: int, seed: int = 999) -> dict[str, Any]:
    """Floor 1: Random orthogonal map (M=0)."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d_src, d_dst)).astype(np.float64)
    Q, _ = np.linalg.qr(G if d_src >= d_dst else G.T)
    W = (Q if d_src >= d_dst else Q.T).astype(np.float32)
    return {
        "kind": "linear",
        "mu_src": np.zeros((1, d_src), dtype=np.float32),
        "mu_dst": np.zeros((1, d_dst), dtype=np.float32),
        "W": W,
    }


def apply_map_to_sequence(
    seq_e: np.ndarray,
    rms_src: float,
    rms_dst: float,
    mapper: dict[str, Any],
) -> np.ndarray:
    """Apply linear, relative, or raw Rosetta map token-by-token, RMS-matched to receiver."""
    if mapper["kind"] == "raw_rosetta":
        out = seq_e.astype(np.float32) @ mapper["W"]
    elif mapper["kind"] == "linear":
        x_norm = seq_e.astype(np.float32) / rms_src
        out_norm = (x_norm - mapper["mu_src"]) @ mapper["W"] + mapper["mu_dst"]
        out = out_norm * rms_dst
    elif mapper["kind"] == "relative":
        x_norm = seq_e.astype(np.float32) / rms_src
        xc = x_norm - mapper["mu_src"]
        xu = xc / (np.linalg.norm(xc, axis=-1, keepdims=True) + 1e-8)
        rel = xu @ mapper["A_src"].T  # [L, K] coordinate-free relative thought!
        out_norm = rel @ mapper["W_inv_dst"] + mapper["mu_dst"]
        out = out_norm * rms_dst
    else:
        raise ValueError(f"Unknown mapper kind: {mapper['kind']}")

    # Match receiver's native Layer-0 embedding RMS uniformly across all arms
    tok_rms = np.sqrt(np.mean(out * out, axis=-1, keepdims=True) + 1e-8)
    return (out / tok_rms * rms_dst).astype(np.float32)


def measure_geometry_retrieval(
    X_src_val: np.ndarray,
    X_dst_val: np.ndarray,
    rms_src: float,
    rms_dst: float,
    mapper: dict[str, Any],
) -> dict[str, float]:
    """Measure held-out sentence cosine similarity and top-1/top-5 retrieval accuracy."""
    pred = apply_map_to_sequence(X_src_val, rms_src, rms_dst, mapper)
    # Center before cosine/retrieval to avoid stopword mean bias
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = X_dst_val - X_dst_val.mean(axis=0, keepdims=True)
    pn = pc / (np.linalg.norm(pc, axis=-1, keepdims=True) + 1e-8)
    tn = tc / (np.linalg.norm(tc, axis=-1, keepdims=True) + 1e-8)
    sims = pn @ tn.T  # [N, N]
    diag = np.diag(sims)
    ranks = np.argsort(-sims, axis=-1)
    r1 = float(np.mean(ranks[:, 0] == np.arange(len(sims))))
    r5 = float(np.mean([i in ranks[i, :5] for i in range(len(sims))]))
    return {
        "val_sent_cos": round(float(diag.mean()), 4),
        "val_ret_at_1": round(r1, 4),
        "val_ret_at_5": round(r5, 4),
    }


# ---------------------------------------------------------------------------
# Receiver Generation from Continuous Layer-0 Embeddings (1 model loaded)
# ---------------------------------------------------------------------------

def _build_chat_parts_generic(tok: Any, prompt: str) -> tuple[list[int], list[int], set[int]]:
    marker = "<<<NEURALESE_SLOT>>>"
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": f"{marker}\n{prompt}"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    pre_str, suf_str = rendered.split(marker, 1)
    pre_ids = tok.encode(pre_str, add_special_tokens=False)
    suf_ids = tok.encode(suf_str, add_special_tokens=False)

    stop_ids: set[int] = set()
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, (list, tuple, set)):
        stop_ids.update(int(x) for x in eos)
    elif eos is not None:
        stop_ids.add(int(eos))
    for special in ("<|end|>", "<|eot_id|>", "<|im_end|>"):
        ids = tok.encode(special, add_special_tokens=False)
        if len(ids) == 1:
            stop_ids.add(int(ids[0]))
    return pre_ids, suf_ids, stop_ids


def _forward_from_embeds(model: Any, embeds: mx.array, cache: list[Any]) -> mx.array:
    inner = model.model
    mask = create_attention_mask(embeds, cache[0])
    h = embeds
    for layer, c in zip(inner.layers, cache):
        h = layer(h, mask, c)
    h = inner.norm(h)
    if getattr(model.args, "tie_word_embeddings", False):
        return inner.embed_tokens.as_linear(h[:, -1:, :])[:, 0, :]
    return model.lm_head(h[:, -1:, :])[:, 0, :]


def generate_receiver(
    model: Any,
    tok: Any,
    soft_embeds_np: np.ndarray | None,
    prompt: str,
    max_tokens: int = 48,
    english_passage: str | None = None,
) -> str:
    pre_ids, suf_ids, stop_ids = _build_chat_parts_generic(tok, prompt)
    emb_fn = model.model.embed_tokens
    suf_e = emb_fn(mx.array([suf_ids], dtype=mx.int32))
    dtype = suf_e.dtype
    parts: list[mx.array] = []
    if pre_ids:
        parts.append(emb_fn(mx.array([pre_ids], dtype=mx.int32)))
    if english_passage is not None:
        eng_ids = tok.encode(english_passage.strip(), add_special_tokens=False)
        parts.append(emb_fn(mx.array([eng_ids], dtype=mx.int32)))
    elif soft_embeds_np is not None:
        parts.append(mx.array(soft_embeds_np[None, :, :], dtype=dtype))
    parts.append(suf_e)
    prefill = mx.concatenate(parts, axis=1)

    cache = make_prompt_cache(model)
    logits = _forward_from_embeds(model, prefill, cache)
    out_ids: list[int] = []
    for _ in range(max_tokens):
        nt = int(mx.argmax(logits, axis=-1).item())
        if nt in stop_ids:
            break
        out_ids.append(nt)
        logits = model(mx.array([[nt]], dtype=mx.int32), cache=cache)[:, -1, :]
    return tok.decode(out_ids).strip()


def _slice_seq(flat_e: np.ndarray, offsets: np.ndarray, i: int) -> np.ndarray:
    return flat_e[int(offsets[i]) : int(offsets[i + 1])]


def eval_arm_on_receiver(
    model: Any,
    tok: Any,
    test_data: dict[str, Any],
    src_cache: dict[str, Any] | None,
    rms_dst: float,
    mapper: dict[str, Any] | None,
    mode: str = "neuralese",
    limit_qa: int | None = None,
    limit_recon: int | None = None,
    run_sidebars: bool = False,
) -> dict[str, Any]:
    qa_items = test_data["qa"][:limit_qa] if limit_qa else test_data["qa"]
    rec_items = test_data["recon"][:limit_recon] if limit_recon else test_data["recon"]

    qa_f1s, qa_conts, qa_logs = [], [], []
    for i, item in enumerate(qa_items):
        prompt = f"Answer concisely in English based on the text above in a few words.\nQuestion: {item['question']}"
        if mode == "blind":
            pred = generate_receiver(model, tok, None, prompt, max_tokens=24)
        elif mode == "english":
            pred = generate_receiver(model, tok, None, prompt, max_tokens=24, english_passage=item["passage"])
        else:
            assert src_cache is not None and mapper is not None
            seq = _slice_seq(src_cache["test_qa_e"], src_cache["test_qa_off"], i)
            soft = apply_map_to_sequence(seq, float(src_cache["core_rms"]), rms_dst, mapper)
            pred = generate_receiver(model, tok, soft, prompt, max_tokens=24)
        f1 = best_f1(pred, item["all_answers"])
        ct = any_contains(pred, item["all_answers"])
        qa_f1s.append(f1)
        qa_conts.append(ct)
        qa_logs.append({"id": item["id"], "gold": item["answer"], "pred": pred, "f1": round(f1, 4), "contains": ct})

    rec_rls, rec_logs = [], []
    for i, item in enumerate(rec_items):
        prompt = "Repeat the exact text above word for word."
        if mode == "blind":
            pred = ""
        elif mode == "english":
            pred = generate_receiver(model, tok, None, prompt, max_tokens=110, english_passage=item["passage"])
        else:
            assert src_cache is not None and mapper is not None
            seq = _slice_seq(src_cache["test_recon_e"], src_cache["test_recon_off"], i)
            soft = apply_map_to_sequence(seq, float(src_cache["core_rms"]), rms_dst, mapper)
            pred = generate_receiver(model, tok, soft, prompt, max_tokens=110)
        rl = rouge_l_f1(pred, item["passage"])
        rec_rls.append(rl)
        rec_logs.append({"id": item["id"], "pred": pred[:180], "rouge_l": round(rl, 4)})

    sidebars: dict[str, Any] = {}
    if run_sidebars and src_cache is not None and mapper is not None and mode == "neuralese":
        oak_seq = _slice_seq(src_cache["test_sb_e"], src_cache["test_sb_off"], 0)
        voy_seq = _slice_seq(src_cache["test_sb_e"], src_cache["test_sb_off"], 1)
        oak_soft = apply_map_to_sequence(oak_seq, float(src_cache["core_rms"]), rms_dst, mapper)
        voy_soft = apply_map_to_sequence(voy_seq, float(src_cache["core_rms"]), rms_dst, mapper)
        oak_out = generate_receiver(
            model, tok, oak_soft,
            f"Answer concisely based on the text above.\nQuestion: {test_data['sidebars']['oakridge']['question']}",
            max_tokens=48,
        )
        voy_out = generate_receiver(model, tok, voy_soft, "Repeat the exact text above word for word.", max_tokens=110)
        sidebars = {
            "oakridge": oak_out,
            "voyager": voy_out,
            "voyager_rouge_l": round(rouge_l_f1(voy_out, test_data["sidebars"]["voyager"]["passage"]), 4),
        }

    return {
        "qa_f1": bootstrap_ci(qa_f1s),
        "qa_contains": bootstrap_ci(qa_conts),
        "recon_rouge_l": bootstrap_ci(rec_rls),
        "raw_qa_f1s": [round(x, 4) for x in qa_f1s],
        "raw_rec_rls": [round(x, 4) for x in rec_rls],
        "qa_logs": qa_logs,
        "recon_logs": rec_logs,
        "sidebars": sidebars,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment A: Zero-Vocab Stranger Hub")
    parser.add_argument("--limit", type=int, default=None, help="Limit Q&A/Recon items for smoke test")
    parser.add_argument("--m-values", type=str, default="25,100,500,2000,5000")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_data = json.loads((DATA_DIR / "test_set.json").read_text())
    m_vals = [int(x.strip()) for x in args.m_values.split(",") if x.strip()]

    # Load pre-cached activation files (pure float arrays — zero vocab!)
    c_qwen = dict(np.load(str(CACHE_DIR / "qwen3_en.npz")))
    c_phi = dict(np.load(str(CACHE_DIR / "phi4_en.npz")))
    c_llama = dict(np.load(str(CACHE_DIR / "llama31_en.npz")))
    es_path = CACHE_DIR / "llama31_es.npz"
    c_llama_es = dict(np.load(str(es_path))) if es_path.exists() else None
    ros_path = CACHE_DIR / "rosetta_qwen3_llama31.npz"
    rosetta_ceil = dict(np.load(str(ros_path))) if ros_path.exists() else None

    rms_q = float(c_qwen["core_rms"])
    rms_p = float(c_phi["core_rms"])
    rms_l = float(c_llama["core_rms"])
    print("=" * 84)
    print("EXPERIMENT A · ZERO-VOCAB STRANGER HUB (Qwen3-4B <-> Hub <-> Llama-3.1-8B)")
    print(f"Core RMS: Qwen3={rms_q:.5f} | Phi-4={rms_p:.5f} | Llama-3.1={rms_l:.5f}")
    print("=" * 84)

    # Normalized calibration arrays (unit RMS per model)
    Xq_tr, Xq_val = c_qwen["X_train_l0"] / rms_q, c_qwen["X_val_l0"] / rms_q
    Xp_tr, Xp_val = c_phi["X_train_l0"] / rms_p, c_phi["X_val_l0"] / rms_p
    Xl_tr, Xl_val = c_llama["X_train_l0"] / rms_l, c_llama["X_val_l0"] / rms_l

    # 1) Precompute all closed-form mappers & sentence-retrieval diagnostics on CPU (fast!)
    t0 = time.perf_counter()
    mappers_q2l: dict[str, dict[str, Any]] = {}
    geo_diag: dict[str, dict[str, Any]] = {}

    mappers_q2l["floor_random_M0"] = make_random_map(Xq_tr.shape[1], Xl_tr.shape[1], seed=999)
    geo_diag["floor_random_M0"] = measure_geometry_retrieval(c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, mappers_q2l["floor_random_M0"])

    best_m = max(m_vals)
    best_hub_adapters: dict[str, Any] = {}

    for M in m_vals:
        if M > len(Xq_tr):
            continue
        hub = fit_spectral_hub(Xq_tr[:M], Xp_tr[:M], Xq_val, Xp_val)
        ad_q = fit_model_to_frozen_hub(Xq_tr[:M], Xq_val, hub)
        ad_p = fit_model_to_frozen_hub(Xp_tr[:M], Xp_val, hub)
        ad_l = fit_model_to_frozen_hub(Xl_tr[:M], Xl_val, hub)

        # H1: Qwen3 -> Frozen Hub -> Llama-3.1
        k_h1 = f"H1_spectral_M{M}"
        mappers_q2l[k_h1] = compose_hub_map(ad_q, ad_l)
        geo_diag[k_h1] = measure_geometry_retrieval(c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, mappers_q2l[k_h1])

        # H2: Moschella Relative Representations
        k_h2 = f"H2_relative_M{M}"
        mappers_q2l[k_h2] = fit_relative_hub_map(Xq_tr[:M], Xq_val, Xl_tr[:M], Xl_val)
        geo_diag[k_h2] = measure_geometry_retrieval(c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, mappers_q2l[k_h2])

        # Ceiling 1: Direct Pairwise Sentence-Calibrated Qwen3 -> Llama-3.1
        k_c1 = f"C1_pairwise_M{M}"
        mappers_q2l[k_c1] = fit_direct_pairwise(Xq_tr[:M], Xq_val, Xl_tr[:M], Xl_val)
        geo_diag[k_c1] = measure_geometry_retrieval(c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, mappers_q2l[k_c1])

        print(
            f"  M={M:4d} (val ret@1 / cos) | "
            f"H1_Hub: {geo_diag[k_h1]['val_ret_at_1']*100:5.1f}% ({geo_diag[k_h1]['val_sent_cos']:.3f}) | "
            f"H2_Rel: {geo_diag[k_h2]['val_ret_at_1']*100:5.1f}% ({geo_diag[k_h2]['val_sent_cos']:.3f}) | "
            f"C1_Pair: {geo_diag[k_c1]['val_ret_at_1']*100:5.1f}% ({geo_diag[k_c1]['val_sent_cos']:.3f})",
            flush=True,
        )

        if M == best_m:
            best_hub_adapters = {"qwen3": ad_q, "phi4": ad_p, "llama31": ad_l}

    # Arm H3: Zero-Lexical-Overlap Cross-Lingual Hub (EN Hub <-> ES Llama-3.1, full & cognate-clean!)
    es_meta_path = DATA_DIR / "calibration_es.json"
    if c_llama_es is not None and es_meta_path.exists():
        es_meta = json.loads(es_meta_path.read_text())
        M_es = len(c_llama_es["X_train_l0"])
        n_v_es = len(c_llama_es["X_val_l0"])
        rms_l_es = float(c_llama_es["core_rms"])
        Xl_es_tr = c_llama_es["X_train_l0"] / rms_l_es
        Xl_es_val = c_llama_es["X_val_l0"] / rms_l_es

        # Full EN->ES
        hub_es = fit_spectral_hub(Xq_tr[:M_es], Xp_tr[:M_es], Xq_val[:n_v_es], Xp_val[:n_v_es])
        ad_q_es = fit_model_to_frozen_hub(Xq_tr[:M_es], Xq_val[:n_v_es], hub_es)
        ad_l_es = fit_model_to_frozen_hub(Xl_es_tr, Xl_es_val, hub_es)
        k_h3 = f"H3_crosslingual_full_M{M_es}"
        mappers_q2l[k_h3] = compose_hub_map(ad_q_es, ad_l_es)
        geo_diag[k_h3] = measure_geometry_retrieval(c_qwen["X_val_l0"][:n_v_es], c_llama["X_val_l0"][:n_v_es], rms_q, rms_l, mappers_q2l[k_h3])
        print(
            f"  H3 EN->ES full (M={M_es:4d}) | "
            f"val ret@1={geo_diag[k_h3]['val_ret_at_1']*100:5.1f}% (cos={geo_diag[k_h3]['val_sent_cos']:.3f})",
            flush=True,
        )

        # Strictly cognate/number/proper-noun-filtered EN->ES
        c_tr = es_meta.get("clean_train_indices", [])
        c_va = es_meta.get("clean_val_indices", [])
        if len(c_tr) >= 50 and len(c_va) >= 15:
            hub_esc = fit_spectral_hub(Xq_tr[c_tr], Xp_tr[c_tr], Xq_val[c_va], Xp_val[c_va])
            ad_q_esc = fit_model_to_frozen_hub(Xq_tr[c_tr], Xq_val[c_va], hub_esc)
            ad_l_esc = fit_model_to_frozen_hub(Xl_es_tr[c_tr], Xl_es_val[c_va], hub_esc)
            k_h3c = f"H3_crosslingual_clean_M{len(c_tr)}"
            mappers_q2l[k_h3c] = compose_hub_map(ad_q_esc, ad_l_esc)
            geo_diag[k_h3c] = measure_geometry_retrieval(c_qwen["X_val_l0"][c_va], c_llama["X_val_l0"][c_va], rms_q, rms_l, mappers_q2l[k_h3c])
            print(
                f"  H3 EN->ES clean (M={len(c_tr):3d}) | "
                f"val ret@1={geo_diag[k_h3c]['val_ret_at_1']*100:5.1f}% (cos={geo_diag[k_h3c]['val_sent_cos']:.3f})",
                flush=True,
            )

    if rosetta_ceil is not None:
        mappers_q2l["C2_vocab_rosetta"] = {"kind": "raw_rosetta", "W": rosetta_ceil["W"]}
        geo_diag["C2_vocab_rosetta"] = measure_geometry_retrieval(
            c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, mappers_q2l["C2_vocab_rosetta"]
        )
        print(
            f"  C2 Vocab Rosetta        | "
            f"val ret@1={geo_diag['C2_vocab_rosetta']['val_ret_at_1']*100:5.1f}% (cos={geo_diag['C2_vocab_rosetta']['val_sent_cos']:.3f})",
            flush=True,
        )

    # Prominent Mid-Layer L/2 Conceptual Hub Diagnostic (whole-sentence contextual geometry!)
    n_mid_tot = len(c_qwen["X_val_mid"])
    n_mid_tr = int(n_mid_tot * 0.7)
    qm_tr, qm_te = c_qwen["X_val_mid"][:n_mid_tr], c_qwen["X_val_mid"][n_mid_tr:]
    pm_tr, pm_te = c_phi["X_val_mid"][:n_mid_tr], c_phi["X_val_mid"][n_mid_tr:]
    lm_tr, lm_te = c_llama["X_val_mid"][:n_mid_tr], c_llama["X_val_mid"][n_mid_tr:]
    rqm, rpm, rlm = float(np.sqrt(np.mean(qm_tr**2))), float(np.sqrt(np.mean(pm_tr**2))), float(np.sqrt(np.mean(lm_tr**2)))
    mid_hub = fit_spectral_hub(qm_tr / rqm, pm_tr / rpm, qm_te / rqm, pm_te / rpm, max_rank=min(n_mid_tr, 512))
    mid_h1 = compose_hub_map(
        fit_model_to_frozen_hub(qm_tr / rqm, qm_te / rqm, mid_hub),
        fit_model_to_frozen_hub(lm_tr / rlm, lm_te / rlm, mid_hub),
    )
    mid_h2 = fit_relative_hub_map(qm_tr / rqm, qm_te / rqm, lm_tr / rlm, lm_te / rlm, max_anchors=n_mid_tr)
    mid_c1 = fit_direct_pairwise(qm_tr / rqm, qm_te / rqm, lm_tr / rlm, lm_te / rlm)
    mid_rnd = make_random_map(qm_tr.shape[1], lm_tr.shape[1], seed=321)
    mid_geo = {
        "n_fit": n_mid_tr,
        "n_test": len(qm_te),
        "H1_spectral_hub": measure_geometry_retrieval(qm_te, lm_te, rqm, rlm, mid_h1),
        "H2_relative_rep": measure_geometry_retrieval(qm_te, lm_te, rqm, rlm, mid_h2),
        "C1_pairwise": measure_geometry_retrieval(qm_te, lm_te, rqm, rlm, mid_c1),
        "floor_random": measure_geometry_retrieval(qm_te, lm_te, rqm, rlm, mid_rnd),
    }
    print(
        f"  [Mid-Layer L/2 Conceptual Hub ({n_mid_tr} fit / {len(qm_te)} held-out)]\n"
        f"    H1 Hub:  ret@1={mid_geo['H1_spectral_hub']['val_ret_at_1']*100:5.1f}% | ret@5={mid_geo['H1_spectral_hub']['val_ret_at_5']*100:5.1f}% | cos={mid_geo['H1_spectral_hub']['val_sent_cos']:.3f}\n"
        f"    H2 Rel:  ret@1={mid_geo['H2_relative_rep']['val_ret_at_1']*100:5.1f}% | ret@5={mid_geo['H2_relative_rep']['val_ret_at_5']*100:5.1f}% | cos={mid_geo['H2_relative_rep']['val_sent_cos']:.3f}\n"
        f"    C1 Pair: ret@1={mid_geo['C1_pairwise']['val_ret_at_1']*100:5.1f}% | ret@5={mid_geo['C1_pairwise']['val_ret_at_5']*100:5.1f}% | cos={mid_geo['C1_pairwise']['val_sent_cos']:.3f}\n"
        f"    Random:  ret@1={mid_geo['floor_random']['val_ret_at_1']*100:5.1f}% | ret@5={mid_geo['floor_random']['val_ret_at_5']*100:5.1f}% | cos={mid_geo['floor_random']['val_sent_cos']:.3f}",
        flush=True,
    )
    print(f"Closed-form Hub math finished in {time.perf_counter() - t0:.1f}s.\n", flush=True)

    # 2) Generative Evaluation on Receiver C = Llama-3.1-8B (loads ONLY Llama-3.1, ~16 GB!)
    # Primary arms get full N=150 Q&A items for tight paired-bootstrap CIs; exploratory M<5000 arms get N=50.
    primary_arms = {
        "floor_blind", "floor_random_M0", "ceiling_english",
        f"H1_spectral_M{best_m}", f"C1_pairwise_M{best_m}", "C2_vocab_rosetta",
    } | {k for k in mappers_q2l if k.startswith("H3_")}

    limit_primary_qa = args.limit if args.limit else len(test_data["qa"])
    limit_expl_qa = min(args.limit, 50) if args.limit else min(50, len(test_data["qa"]))
    limit_rec = min(args.limit, len(test_data["recon"])) if args.limit else len(test_data["recon"])

    results_q2l: dict[str, Any] = {}
    results_multi: dict[str, Any] = {}

    print(f"[Stage 2] Loading Llama-3.1-8B-Instruct alone (~16 GB) | primary N={limit_primary_qa}, exploratory N={limit_expl_qa}...", flush=True)
    with gpu_lock():
        m_llama, tok_llama = mlx_load(MODEL_PATHS["llama31"])

        print("  Eval Floor 0 (Blind Llama-3.1)...", flush=True)
        results_q2l["floor_blind"] = eval_arm_on_receiver(m_llama, tok_llama, test_data, None, rms_l, None, mode="blind", limit_qa=limit_primary_qa, limit_recon=limit_rec)
        print(f"    -> F1={results_q2l['floor_blind']['qa_f1']['mean']*100:.1f}% | Contains={results_q2l['floor_blind']['qa_contains']['mean']*100:.1f}%", flush=True)

        print("  Eval Ceiling 3 (English Oracle on Llama-3.1)...", flush=True)
        results_q2l["ceiling_english"] = eval_arm_on_receiver(m_llama, tok_llama, test_data, None, rms_l, None, mode="english", limit_qa=limit_primary_qa, limit_recon=limit_rec)
        print(
            f"    -> F1={results_q2l['ceiling_english']['qa_f1']['mean']*100:.1f}% | "
            f"Contains={results_q2l['ceiling_english']['qa_contains']['mean']*100:.1f}% | "
            f"ROUGE-L={results_q2l['ceiling_english']['recon_rouge_l']['mean']:.3f}",
            flush=True,
        )

        # Run Primary Arms FIRST (full N=150 Q&A, N=20 Recon), then exploratory M curve (N=50 Q&A, N=8 Recon)
        arm_order = [
            "floor_random_M0",
            f"H1_spectral_M{best_m}",
            f"C1_pairwise_M{best_m}",
            "C2_vocab_rosetta",
            f"H2_relative_M{best_m}",
        ]
        for extra in mappers_q2l:
            if extra.startswith("H3_") and extra not in arm_order:
                arm_order.append(extra)
        for M in m_vals:
            if M == best_m:
                continue
            for pref in ("H1_spectral", "C1_pairwise"):
                k_arm = f"{pref}_M{M}"
                if k_arm in mappers_q2l and k_arm not in arm_order:
                    arm_order.append(k_arm)
        arm_order = [a for a in arm_order if a in mappers_q2l]

        for arm in arm_order:
            is_prim = arm in primary_arms
            arm_n = limit_primary_qa if is_prim else limit_expl_qa
            arm_rec_n = limit_rec if is_prim else min(8, limit_rec)
            run_sb = arm in (f"H1_spectral_M{best_m}", f"H2_relative_M{best_m}", f"C1_pairwise_M{best_m}", "C2_vocab_rosetta") or arm.startswith("H3_")
            t_arm = time.perf_counter()
            res = eval_arm_on_receiver(
                m_llama, tok_llama, test_data, c_qwen, rms_l, mappers_q2l[arm],
                mode="neuralese", limit_qa=arm_n, limit_recon=arm_rec_n, run_sidebars=run_sb,
            )
            res["geometry"] = geo_diag.get(arm, {})
            res["n_qa_eval"] = arm_n
            results_q2l[arm] = res
            print(
                f"  {arm:28s} (N={arm_n:3d}) | F1={res['qa_f1']['mean']*100:5.1f}% [{res['qa_f1']['lo']*100:4.1f},{res['qa_f1']['hi']*100:4.1f}] | "
                f"Cont={res['qa_contains']['mean']*100:5.1f}% | RL={res['recon_rouge_l']['mean']:.3f} ({time.perf_counter()-t_arm:.0f}s)",
                flush=True,
            )
            if res["sidebars"]:
                print(f"    Oakridge -> {res['sidebars']['oakridge'][:100]!r}", flush=True)
                print(f"    Voyager (RL={res['sidebars']['voyager_rouge_l']:.2f}) -> {res['sidebars']['voyager'][:100]!r}", flush=True)

        # Multi-pair check 1: Phi-4 -> Frozen Hub -> Llama-3.1
        if best_hub_adapters:
            map_p2l = compose_hub_map(best_hub_adapters["phi4"], best_hub_adapters["llama31"])
            res_p2l = eval_arm_on_receiver(
                m_llama, tok_llama, test_data, c_phi, rms_l, map_p2l,
                mode="neuralese", limit_qa=limit_expl_qa, limit_recon=limit_rec, run_sidebars=True,
            )
            res_p2l["geometry"] = measure_geometry_retrieval(c_phi["X_val_l0"], c_llama["X_val_l0"], rms_p, rms_l, map_p2l)
            results_multi[f"Phi4_to_Hub_to_Llama31_M{best_m}"] = res_p2l
            print(
                f"  [Multi-Pair] Phi4->Hub->Llama31 (M={best_m}, N={limit_expl_qa}) | "
                f"F1={res_p2l['qa_f1']['mean']*100:5.1f}% | Cont={res_p2l['qa_contains']['mean']*100:5.1f}% | "
                f"RL={res_p2l['recon_rouge_l']['mean']:.3f}",
                flush=True,
            )

        del m_llama, tok_llama
        mx.clear_cache()

    # 3) Multi-pair check 2: Stranger AS SENDER (Llama-3.1 -> Frozen Hub -> Phi-4-mini, ~8 GB!)
    if best_hub_adapters:
        print("\n[Stage 3] Loading Phi-4-mini alone (~8 GB) to test Stranger AS SENDER (Llama-3.1 -> Hub -> Phi-4)...", flush=True)
        with gpu_lock():
            m_phi, tok_phi = mlx_load(MODEL_PATHS["phi4"])
            map_l2p = compose_hub_map(best_hub_adapters["llama31"], best_hub_adapters["phi4"])
            res_l2p = eval_arm_on_receiver(
                m_phi, tok_phi, test_data, c_llama, rms_p, map_l2p,
                mode="neuralese", limit_qa=limit_expl_qa, limit_recon=limit_rec, run_sidebars=True,
            )
            res_l2p["geometry"] = measure_geometry_retrieval(c_llama["X_val_l0"], c_phi["X_val_l0"], rms_l, rms_p, map_l2p)
            res_phi_eng = eval_arm_on_receiver(m_phi, tok_phi, test_data, None, rms_p, None, mode="english", limit_qa=limit_expl_qa, limit_recon=limit_rec)
            res_phi_rnd = eval_arm_on_receiver(
                m_phi, tok_phi, test_data, c_llama, rms_p, make_random_map(Xl_tr.shape[1], Xp_tr.shape[1], seed=777),
                mode="neuralese", limit_qa=limit_expl_qa, limit_recon=limit_rec,
            )
            results_multi[f"Llama31_to_Hub_to_Phi4_M{best_m}"] = res_l2p
            results_multi["Phi4_english_oracle"] = res_phi_eng
            results_multi["Llama31_to_Phi4_random_floor"] = res_phi_rnd
            print(
                f"  [Multi-Pair] Llama31->Hub->Phi4 (M={best_m}, N={limit_expl_qa}) | "
                f"F1={res_l2p['qa_f1']['mean']*100:5.1f}% (Rand={res_phi_rnd['qa_f1']['mean']*100:4.1f}%, Eng={res_phi_eng['qa_f1']['mean']*100:5.1f}%) | "
                f"RL={res_l2p['recon_rouge_l']['mean']:.3f}",
                flush=True,
            )
            del m_phi, tok_phi
            mx.clear_cache()

    # 4) Automated Pre-Committed Pass / Inconclusive / Fail Scorecard (SPEC v2)
    cal_en_json = json.loads((DATA_DIR / "calibration_en.json").read_text())
    seen_flags = _answer_word_seen_flags(test_data["qa"][:limit_primary_qa], cal_en_json["train_sentences"][:best_m])

    blind_f1s = results_q2l["floor_blind"]["raw_qa_f1s"]
    rand_f1s = results_q2l["floor_random_M0"]["raw_qa_f1s"]
    eff_floor_name = "floor_blind" if np.mean(blind_f1s) >= np.mean(rand_f1s) else "floor_random_M0"
    eff_floor_f1s = blind_f1s if eff_floor_name == "floor_blind" else rand_f1s
    blind_missed_idx = [i for i, v in enumerate(blind_f1s) if v < 0.25]

    best_h1_key = f"H1_spectral_M{best_m}"
    best_c1_key = f"C1_pairwise_M{best_m}"
    h1_f1s = results_q2l[best_h1_key]["raw_qa_f1s"]
    c1_f1s = results_q2l[best_c1_key]["raw_qa_f1s"]

    h1_lift = bootstrap_diff_ci(h1_f1s, eff_floor_f1s)
    h1_rl = results_q2l[best_h1_key]["recon_rouge_l"]["mean"]
    h1_missed_lift = (
        bootstrap_diff_ci([h1_f1s[i] for i in blind_missed_idx], [eff_floor_f1s[i] for i in blind_missed_idx])
        if blind_missed_idx else None
    )

    # Unseen-calibration-word stratification (implicit dictionary check!)
    seen_idx = [i for i, fl in enumerate(seen_flags) if fl]
    unseen_idx = [i for i, fl in enumerate(seen_flags) if not fl]
    word_strat = {
        "n_seen_answer_items": len(seen_idx),
        "n_unseen_answer_items": len(unseen_idx),
        "H1_seen_f1": bootstrap_ci([h1_f1s[i] for i in seen_idx]) if seen_idx else None,
        "H1_unseen_f1": bootstrap_ci([h1_f1s[i] for i in unseen_idx]) if unseen_idx else None,
        "Blind_unseen_f1": bootstrap_ci([blind_f1s[i] for i in unseen_idx]) if unseen_idx else None,
        "C1_unseen_f1": bootstrap_ci([c1_f1s[i] for i in unseen_idx]) if unseen_idx else None,
        "C2_rosetta_unseen_f1": bootstrap_ci([results_q2l["C2_vocab_rosetta"]["raw_qa_f1s"][i] for i in unseen_idx]) if ("C2_vocab_rosetta" in results_q2l and unseen_idx) else None,
    }

    ret_ci = bootstrap_ratio_ci(h1_f1s, c1_f1s)

    def _verdict_c1(lift: dict[str, float], rl: float) -> str:
        if lift["diff"] >= 0.20 and lift["lo"] > 0 and rl >= 0.45:
            return "PASS"
        if lift["diff"] >= 0.10 and lift["lo"] > 0:
            return "INCONCLUSIVE"
        return "FAIL"

    def _verdict_c2(ratio: float) -> str:
        if ratio >= 0.80:
            return "PASS"
        if ratio >= 0.60:
            return "INCONCLUSIVE"
        return "FAIL"

    h3_clean_keys = [k for k in results_q2l if k.startswith("H3_crosslingual_clean")]
    h3_full_keys = [k for k in results_q2l if k.startswith("H3_crosslingual_full")]
    h3_primary_key = h3_clean_keys[0] if h3_clean_keys else (h3_full_keys[0] if h3_full_keys else None)
    h3_lift = bootstrap_diff_ci(results_q2l[h3_primary_key]["raw_qa_f1s"], eff_floor_f1s) if h3_primary_key else None
    h3_full_lift = bootstrap_diff_ci(results_q2l[h3_full_keys[0]]["raw_qa_f1s"], eff_floor_f1s) if h3_full_keys else None

    def _verdict_c3(lift: dict[str, float] | None) -> str:
        if lift is None:
            return "NOT_RUN"
        if lift["diff"] >= 0.10 and lift["lo"] > 0:
            return "PASS"
        if lift["diff"] >= 0.05 and lift["lo"] > 0:
            return "INCONCLUSIVE"
        return "FAIL"

    scorecard = {
        "effective_floor": {
            "winner": eff_floor_name,
            "blind_f1": results_q2l["floor_blind"]["qa_f1"]["mean"],
            "random_f1": results_q2l["floor_random_M0"]["qa_f1"]["mean"],
            "n_blind_missed": len(blind_missed_idx),
        },
        "criterion1_primary_H1_M5000": {
            "lift_vs_effective_floor": h1_lift,
            "lift_on_blind_missed_subset": h1_missed_lift,
            "recon_rouge_l": h1_rl,
            "verdict": _verdict_c1(h1_lift, h1_rl),
        },
        "criterion2_hub_tax_H1_vs_C1": {
            "paired_retention_ratio": ret_ci,
            "hub_tax_pct": round((1.0 - ret_ci["ratio"]) * 100.0, 2),
            "verdict": _verdict_c2(ret_ci["ratio"]),
        },
        "criterion3_crosslingual_H3": {
            "primary_key": h3_primary_key,
            "clean_lift_vs_effective_floor": h3_lift,
            "full_lift_vs_effective_floor": h3_full_lift,
            "verdict": _verdict_c3(h3_lift),
        },
        "implicit_dictionary_check": word_strat,
    }

    payload = {
        "spec": "experiments/stranger/SPEC.md",
        "m_values": m_vals,
        "limit": args.limit,
        "core_rms": {"qwen3": rms_q, "phi4": rms_p, "llama31": rms_l},
        "mid_layer_hub_diagnostic": mid_geo,
        "scorecard": scorecard,
        "qwen3_to_llama31": results_q2l,
        "multi_pair": results_multi,
    }
    out_file = RESULTS_DIR / ("stranger_smoke.json" if args.limit else "stranger_eval.json")
    out_file.write_text(json.dumps(payload, indent=2))

    print("\n" + "=" * 84)
    print("PRE-COMMITTED SCORECARD (experiments/stranger/SPEC.md)")
    print("=" * 84)
    print(json.dumps(scorecard, indent=2))
    print(f"Saved full results to {out_file}")


if __name__ == "__main__":
    main()
