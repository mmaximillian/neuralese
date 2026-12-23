"""Sequential 1-model-at-a-time MLX activation cache & Spanish translator for Exp A.

Peak RAM <= 18 GB (loads ONLY one model at a time, never edits src/ or existing checkpoints).
Respects lock: experiments/stranger/.gpu.lock.

Usage:
  uv run python experiments/stranger/cache_activations.py --model qwen3
  uv run python experiments/stranger/cache_activations.py --model phi4
  uv run python experiments/stranger/cache_activations.py --model llama31
  uv run python experiments/stranger/cache_activations.py --translate-es 1000
  uv run python experiments/stranger/cache_activations.py --model llama31 --lang es
  uv run python experiments/stranger/cache_activations.py --vocab-rosetta
"""

from __future__ import annotations

import argparse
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
LOCK_DIR = EXP_DIR / ".gpu.lock"

MODEL_PATHS: dict[str, str] = {
    "qwen3": "Qwen/Qwen3-4B-Instruct-2507",
    "phi4": "microsoft/Phi-4-mini-instruct",
    "llama31": "/Users/guyma/code/curiosities/uor/vendor/meta-llama-3.1-8b-instruct",
}


@contextmanager
def gpu_lock(timeout_s: float = 600.0) -> Iterator[None]:
    """Acquire experiments/stranger/.gpu.lock atomically via mkdir."""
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


def _mean_l0_sentences(model: Any, tok: Any, sentences: list[str]) -> tuple[np.ndarray, float]:
    """Compute ONE mean-pooled Layer-0 embedding per sentence (zero vocab table access!)."""
    emb_layer = model.model.embed_tokens
    vecs: list[np.ndarray] = []
    sq_sum = 0.0
    n_elems = 0
    for s in sentences:
        ids = tok.encode(s.strip(), add_special_tokens=False)
        if not ids:
            ids = [0]
        e = emb_layer(mx.array([ids], dtype=mx.int32))[0].astype(mx.float32)  # [L, d]
        m = mx.mean(e, axis=0)
        sq = mx.sum(e * e)
        mx.eval(m, sq)
        vecs.append(np.array(m, dtype=np.float32))
        sq_sum += float(sq.item())
        n_elems += int(e.shape[0]) * int(e.shape[1])
    core_rms = float(np.sqrt(sq_sum / max(1, n_elems)))
    return np.stack(vecs, axis=0), core_rms


def _mean_mid_hidden_sentences(model: Any, tok: Any, sentences: list[str]) -> np.ndarray:
    """Compute mean-pooled mid-layer (L/2) contextual hidden state per sentence."""
    inner = model.model
    mid_idx = len(inner.layers) // 2 - 1
    vecs: list[np.ndarray] = []
    for i, s in enumerate(sentences):
        ids = tok.encode(s.strip(), add_special_tokens=False)
        if not ids:
            ids = [0]
        h = inner.embed_tokens(mx.array([ids], dtype=mx.int32))
        mask = create_attention_mask(h, None)
        for idx, layer in enumerate(inner.layers):
            h = layer(h, mask, None)
            if idx == mid_idx:
                break
        m = mx.mean(h[0].astype(mx.float32), axis=0)
        mx.eval(m)
        vecs.append(np.array(m, dtype=np.float32))
        if (i + 1) % 100 == 0:
            print(f"    mid-layer hidden: {i + 1}/{len(sentences)}", flush=True)
    return np.stack(vecs, axis=0)


def _extract_test_sequences(model: Any, tok: Any, passages: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate variable-length Layer-0 passage embeddings into `(flat_E, offsets)`."""
    emb_layer = model.model.embed_tokens
    chunks: list[np.ndarray] = []
    offsets = [0]
    for p in passages:
        ids = tok.encode(p.strip(), add_special_tokens=False)
        e = emb_layer(mx.array([ids], dtype=mx.int32))[0].astype(mx.float32)
        mx.eval(e)
        arr = np.array(e, dtype=np.float32)
        chunks.append(arr)
        offsets.append(offsets[-1] + arr.shape[0])
    return np.concatenate(chunks, axis=0), np.array(offsets, dtype=np.int32)


def cache_single_model(model_key: str, lang: str = "en", limit: int | None = None, n_mid: int = 300) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cal_file = DATA_DIR / ("calibration_es.json" if lang == "es" else "calibration_en.json")
    cal = json.loads(cal_file.read_text())
    test_data = json.loads((DATA_DIR / "test_set.json").read_text())

    train_sents = cal["train_sentences"][:limit] if limit else cal["train_sentences"]
    val_sents = cal["val_sentences"][: min(limit, len(cal["val_sentences"]))] if limit else cal["val_sentences"]

    t0 = time.perf_counter()
    print(f"[cache] Loading {model_key} ({MODEL_PATHS[model_key]}) lang={lang} ...", flush=True)
    with gpu_lock():
        model, tok = mlx_load(MODEL_PATHS[model_key])
        d_model = int(model.args.hidden_size)
        print(f"  Loaded in {time.perf_counter() - t0:.1f}s (d={d_model}, layers={len(model.model.layers)})", flush=True)

        t1 = time.perf_counter()
        X_train, core_rms = _mean_l0_sentences(model, tok, train_sents)
        X_val, _ = _mean_l0_sentences(model, tok, val_sents)
        print(
            f"  L0 sentence means done in {time.perf_counter() - t1:.1f}s | "
            f"X_train={X_train.shape}, X_val={X_val.shape}, core_rms={core_rms:.5f}",
            flush=True,
        )

        # Mid-layer contextual hidden states on cal_val subset (for geometric retrieval diagnostic)
        mid_sents = val_sents[: min(n_mid, len(val_sents))]
        t2 = time.perf_counter()
        X_val_mid = _mean_mid_hidden_sentences(model, tok, mid_sents)
        print(f"  Mid-layer means ({X_val_mid.shape}) done in {time.perf_counter() - t2:.1f}s", flush=True)

        save_dict: dict[str, Any] = {
            "X_train_l0": X_train,
            "X_val_l0": X_val,
            "X_val_mid": X_val_mid,
            "core_rms": np.array(core_rms, dtype=np.float32),
            "d_model": np.array(d_model, dtype=np.int32),
        }

        if lang == "en":
            qa_passages = [x["passage"] for x in test_data["qa"]]
            rec_passages = [x["passage"] for x in test_data["recon"]]
            sb_passages = [
                test_data["sidebars"]["oakridge"]["passage"],
                test_data["sidebars"]["voyager"]["passage"],
            ]
            qa_e, qa_off = _extract_test_sequences(model, tok, qa_passages)
            rec_e, rec_off = _extract_test_sequences(model, tok, rec_passages)
            sb_e, sb_off = _extract_test_sequences(model, tok, sb_passages)
            save_dict.update({
                "test_qa_e": qa_e,
                "test_qa_off": qa_off,
                "test_recon_e": rec_e,
                "test_recon_off": rec_off,
                "test_sb_e": sb_e,
                "test_sb_off": sb_off,
            })

    out_path = CACHE_DIR / f"{model_key}_{lang}.npz"
    np.savez(str(out_path), **save_dict)
    print(f"  Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s total.\n", flush=True)


def translate_calibration_to_spanish(n_train: int = 1000, n_val: int = 200) -> None:
    """Translate calibration sentences EN -> ES locally with Qwen3-4B (zero downloads)."""
    cal_en = json.loads((DATA_DIR / "calibration_en.json").read_text())
    src_train = cal_en["train_sentences"][:n_train]
    src_val = cal_en["val_sentences"][:n_val]
    all_src = src_train + src_val

    t0 = time.perf_counter()
    print(f"[translate-es] Batched translating {len(all_src)} calibration sentences EN -> ES with Qwen3-4B...", flush=True)
    translated: list[str] = []

    with gpu_lock():
        from mlx_lm import batch_generate

        model, tok = mlx_load(MODEL_PATHS["qwen3"])
        prompts_ids: list[list[int]] = []
        for sent in all_src:
            p = tok.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "Translate the English sentence into natural Spanish. Output ONLY the Spanish sentence, nothing else.",
                    },
                    {"role": "user", "content": sent},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts_ids.append(tok.encode(p, add_special_tokens=False))

        bs = 32
        for start in range(0, len(prompts_ids), bs):
            chunk = prompts_ids[start : start + bs]
            resp = batch_generate(model, tok, prompts=chunk, max_tokens=56, verbose=False)
            for idx_j, raw_txt in enumerate(resp.texts):
                clean = raw_txt.strip().splitlines()[0].strip() if raw_txt.strip() else all_src[start + idx_j]
                translated.append(clean)
            done = len(translated)
            if done % 256 == 0 or done == len(all_src) or start == 0:
                el = time.perf_counter() - t0
                print(
                    f"  {done:4d}/{len(all_src)} ({el:.1f}s) | EN: {all_src[start][:45]!r} -> ES: {translated[start][:45]!r}",
                    flush=True,
                )

    # Measure exact token/word lexical overlap AND mark strictly cognate-clean pairs
    # (no shared numbers, no shared capitalized proper nouns beyond pos 0, <20% shared word types)
    en_toks_total, shared_toks_total = 0, 0
    clean_train_indices: list[int] = []
    clean_val_indices: list[int] = []
    for idx_i, (en_s, es_s) in enumerate(zip(all_src, translated)):
        ew = set(re.findall(r"[a-z]+", en_s.lower()))
        sw = set(re.findall(r"[a-z]+", es_s.lower()))
        en_nums = set(re.findall(r"\d+", en_s))
        es_nums = set(re.findall(r"\d+", es_s))
        # Mid-sentence capitalized words (proper nouns)
        en_caps = set(re.findall(r"(?<!^)\b[A-Z][a-z]{2,}\b", en_s))
        es_caps = set(re.findall(r"(?<!^)\b[A-Z][a-z]{2,}\b", es_s))
        # Prefix-4 cognate check for words >= 5 chars
        en_p4 = {w[:4] for w in ew if len(w) >= 5}
        es_p4 = {w[:4] for w in sw if len(w) >= 5}
        cog_rate = len(en_p4 & es_p4) / max(1, len(en_p4))
        exact_rate = len(ew & sw) / max(1, len(ew))

        en_toks_total += len(ew)
        shared_toks_total += len(ew & sw)

        is_clean = (len(en_nums & es_nums) == 0) and (len(en_caps & es_caps) == 0) and (exact_rate < 0.15) and (cog_rate < 0.25)
        if is_clean:
            if idx_i < n_train:
                clean_train_indices.append(idx_i)
            else:
                clean_val_indices.append(idx_i - n_train)
    overlap_rate = shared_toks_total / max(1, en_toks_total)

    payload = {
        "source_file": "calibration_en.json",
        "translator": MODEL_PATHS["qwen3"],
        "n_train": n_train,
        "n_val": n_val,
        "en_es_word_overlap_rate": round(overlap_rate, 4),
        "clean_train_indices": clean_train_indices,
        "clean_val_indices": clean_val_indices,
        "train_sentences": translated[:n_train],
        "val_sentences": translated[n_train:],
    }
    out_path = DATA_DIR / "calibration_es.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(
        f"Saved {out_path} in {time.perf_counter() - t0:.1f}s | "
        f"EN/ES word overlap = {overlap_rate * 100:.1f}% | "
        f"strictly cognate-clean pairs: {len(clean_train_indices)}/{n_train} train, {len(clean_val_indices)}/{n_val} val.",
        flush=True,
    )


def build_vocab_rosetta_ceiling() -> None:
    """Ceiling 2 ONLY: Direct shared-vocabulary Ridge matrix Qwen3 -> Llama-3.1.

    Explicitly segregated from zero-vocab Hub code; used solely to measure the Vocab-Free Tax.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("[vocab-rosetta] Computing Ceiling 2 (shared-vocab Ridge Qwen3 -> Llama-3.1)...", flush=True)

    # Load one model at a time to keep RAM low!
    with gpu_lock():
        m_a, tok_a = mlx_load(MODEL_PATHS["qwen3"])
        e_a = np.array(m_a.model.embed_tokens.weight.astype(mx.float32))
        v_a = tok_a.get_vocab()
        del m_a
        mx.clear_cache()

        m_c, tok_c = mlx_load(MODEL_PATHS["llama31"])
        e_c = np.array(m_c.model.embed_tokens.weight.astype(mx.float32))
        v_c = tok_c.get_vocab()
        del m_c
        mx.clear_cache()

    # Decode exact surface strings to find shared anchors
    str_to_id_a: dict[str, int] = {}
    for i in range(e_a.shape[0]):
        s = tok_a.decode([i])
        if s and s not in str_to_id_a:
            str_to_id_a[s] = i

    idx_a, idx_c, weights = [], [], []
    core_re = re.compile(r"^\s?[A-Za-z]{2,16}$")
    digit_re = re.compile(r"^[\s\$\%\.,:\-]*[0-9]+[\.,:%]*$")
    for i in range(e_c.shape[0]):
        s = tok_c.decode([i])
        if s in str_to_id_a:
            idx_a.append(str_to_id_a[s])
            idx_c.append(i)
            if digit_re.match(s):
                weights.append(12.0)
            elif core_re.match(s):
                weights.append(4.0)
            else:
                weights.append(1.0)

    X = e_a[idx_a].astype(np.float64)
    Y = e_c[idx_c].astype(np.float64)
    w = np.array(weights, dtype=np.float64)[:, None]
    Xw = X * np.sqrt(w)
    Yw = Y * np.sqrt(w)

    # Scale-invariant Ridge lambda (so Qwen3's 0.02 RMS isn't over-regularized!)
    x_rms = float(np.sqrt(np.mean(X * X)))
    lam = 0.05 * (x_rms * x_rms) * len(X) / X.shape[1]
    A = Xw.T @ Xw + lam * np.eye(X.shape[1], dtype=np.float64)
    W = np.linalg.solve(A, Xw.T @ Yw).astype(np.float32)

    pred = (X @ W).astype(np.float32)
    cos = np.sum(pred * Y, axis=-1) / (np.linalg.norm(pred, axis=-1) * np.linalg.norm(Y, axis=-1) + 1e-8)
    core_mask = np.array(weights) >= 4.0
    print(
        f"  Matched {len(idx_a):,} shared vocab anchors | cos_all={cos.mean():.4f} | "
        f"cos_core={cos[core_mask].mean():.4f} | done in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    out = CACHE_DIR / "rosetta_qwen3_llama31.npz"
    np.savez(str(out), W=W, n_anchors=np.array(len(idx_a), dtype=np.int32), cos_core=np.array(float(cos[core_mask].mean()), dtype=np.float32))
    print(f"  Saved Ceiling 2 matrix to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential activation caching for Exp A")
    parser.add_argument("--model", choices=["qwen3", "phi4", "llama31"], default=None)
    parser.add_argument("--lang", choices=["en", "es"], default="en")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n-mid", type=int, default=300)
    parser.add_argument("--translate-es", type=int, default=0, help="Translate N train sentences EN->ES")
    parser.add_argument("--vocab-rosetta", action="store_true", help="Compute Ceiling 2 shared-vocab Rosetta")
    args = parser.parse_args()

    if args.translate_es > 0:
        translate_calibration_to_spanish(n_train=args.translate_es, n_val=min(200, args.translate_es // 4))
    if args.model:
        cache_single_model(args.model, lang=args.lang, limit=args.limit, n_mid=args.n_mid)
    if args.vocab_rosetta:
        build_vocab_rosetta_ceiling()


if __name__ == "__main__":
    main()
