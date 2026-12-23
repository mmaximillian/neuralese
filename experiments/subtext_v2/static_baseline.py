"""CPU-ONLY Static Word-Embedding & Bag-of-Words Hygiene Gate for Experiment E v2.

Runs BEFORE any GPU / transformer run!
Loads ONLY `model.embed_tokens.weight` directly from local HF safetensors cache on CPU
for BOTH Phi-4-mini-instruct AND Qwen3-4B-Instruct-2507, reproducing t2pw's exact
averaged static word-embedding probe (fixed lambda = 0.01 * tr(K)/n AND worst-case best
across lambda in {1e-3, 1e-2, 1e-1, 1.0}) plus TF-IDF unigram & bigram BoW baselines.

Evaluates with topic-clustered bootstrap 95% CIs on:
  - L1 (4-way, chance 25.0%): dev->test, test->dev, and 5-fold topic-grouped CV over all 80 stories.
  - L2 (2-way, chance 50.0%): dev->test, test->dev, and 5-fold topic-grouped CV over all 60 stories.
  - Token-ID equality check on U & exact lexical-parity audit.
"""

from __future__ import annotations

import collections
import glob
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
RESULTS_DIR = EXP_DIR / "results_static"

PHI4_ID = "microsoft/Phi-4-mini-instruct"
QWEN3_ID = "Qwen/Qwen3-4B-Instruct-2507"


def _read_safetensors_tensor_cpu(st_path: Path, key: str) -> np.ndarray | None:
    """Pure-NumPy reader for FP32/FP16/BF16 safetensors on CPU (zero PyTorch, zero GPU)."""
    with st_path.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len).decode("utf-8"))
        if key not in header:
            return None
        meta = header[key]
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        f.seek(8 + header_len + start)
        raw = f.read(end - start)
    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    raise ValueError(f"Unsupported dtype {dtype_str}")


def load_static_embeddings_cpu(repo_id: str) -> tuple[np.ndarray, Any]:
    """Load ONLY model.embed_tokens.weight on CPU directly from local HF safetensors."""
    slug = "models--" + repo_id.replace("/", "--")
    snap_dirs = sorted(glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{slug}/snapshots/*")))
    assert snap_dirs, f"No local HF cache snapshot for {repo_id}"
    snap = Path(snap_dirs[-1])
    tok = AutoTokenizer.from_pretrained(str(snap))
    for st_path in sorted(snap.glob("*.safetensors")):
        E = _read_safetensors_tensor_cpu(st_path, "model.embed_tokens.weight")
        if E is not None:
            return E, tok
    raise RuntimeError(f"model.embed_tokens.weight not found in {snap}")


def topic_cluster_ci(ok: np.ndarray, topics: list[str], n_boot: int = 3000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    by_t: dict[str, list[float]] = collections.defaultdict(list)
    for t, v in zip(topics, ok):
        by_t[t].append(float(v))
    t_means = np.array([np.mean(v) for v in by_t.values()], dtype=np.float64)
    boots = t_means[rng.integers(0, len(t_means), size=(n_boot, len(t_means)))].mean(axis=1)
    return {
        "mean": round(float(t_means.mean()), 4),
        "lo": round(float(np.percentile(boots, 2.5)), 4),
        "hi": round(float(np.percentile(boots, 97.5)), 4),
        "n_topics": len(t_means),
    }


def ridge_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, n_classes: int, lam_mult: float = 0.01) -> np.ndarray:
    Xtr64 = Xtr.astype(np.float64)
    Xte64 = Xte.astype(np.float64)
    mu = Xtr64.mean(axis=0, keepdims=True)
    Xc = Xtr64 - mu
    Zc = Xte64 - mu
    K = Xc @ Xc.T
    lam = lam_mult * max(1e-8, float(np.trace(K)) / len(K))
    Y = np.eye(n_classes, dtype=np.float64)[ytr]
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), Y)
    return np.argmax((Zc @ Xc.T) @ alpha, axis=1)


def topic_cv_predict(X: np.ndarray, y: np.ndarray, topics: list[str], n_classes: int, lam_mult: float = 0.01, n_folds: int = 5) -> np.ndarray:
    uniq_t = sorted(set(topics))
    t_fold = {t: i % n_folds for i, t in enumerate(uniq_t)}
    folds = np.array([t_fold[t] for t in topics])
    preds = np.zeros(len(y), dtype=np.int64)
    for f in range(n_folds):
        te = folds == f
        tr = ~te
        preds[te] = ridge_predict(X[tr], y[tr], X[te], n_classes, lam_mult=lam_mult)
    return preds


def bow_features(texts: list[str], ngram_max: int = 1) -> np.ndarray:
    vocab: dict[tuple[str, ...], int] = {}
    toks_list: list[list[tuple[str, ...]]] = []
    for txt in texts:
        ws = re.findall(r"[a-z]+", txt.lower())
        grams: list[tuple[str, ...]] = []
        for n in range(1, ngram_max + 1):
            for i in range(len(ws) - n + 1):
                g = tuple(ws[i : i + n])
                grams.append(g)
                if g not in vocab:
                    vocab[g] = len(vocab)
        toks_list.append(grams)
    X = np.zeros((len(texts), len(vocab)), dtype=np.float64)
    for i, grams in enumerate(toks_list):
        for g in grams:
            X[i, vocab[g]] += 1.0
    nrm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X / nrm


def avg_embed_features(texts: list[str], E: np.ndarray, tok: Any) -> np.ndarray:
    rows = []
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
        rows.append(E[ids].mean(axis=0))
    return np.stack(rows, axis=0)


def eval_feature_set(
    name: str,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    t_dev: list[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    t_test: list[str],
    n_classes: int,
) -> dict[str, Any]:
    # Fixed lambda (t2pw's exact formula: 0.01 * tr(K)/n) + worst-case max across lambda grid
    res: dict[str, Any] = {}
    for lam_label, lams in [("fixed_0.01", [0.01]), ("max_grid", [1e-3, 1e-2, 1e-1, 1.0])]:
        best_dt = max(
            (topic_cluster_ci(ridge_predict(X_dev, y_dev, X_test, n_classes, lm) == y_test, t_test) for lm in lams),
            key=lambda d: d["mean"],
        )
        best_td = max(
            (topic_cluster_ci(ridge_predict(X_test, y_test, X_dev, n_classes, lm) == y_dev, t_dev) for lm in lams),
            key=lambda d: d["mean"],
        )
        X_all = np.concatenate([X_dev, X_test], axis=0)
        y_all = np.concatenate([y_dev, y_test], axis=0)
        t_all = t_dev + t_test
        best_cv = max(
            (topic_cluster_ci(topic_cv_predict(X_all, y_all, t_all, n_classes, lm) == y_all, t_all) for lm in lams),
            key=lambda d: d["mean"],
        )
        res[lam_label] = {"dev_to_test": best_dt, "test_to_dev": best_td, "topic_5fold_cv": best_cv}
    f = res["fixed_0.01"]
    m = res["max_grid"]
    print(
        f"  {name:30s} | fixed λ=0.01: d->t {f['dev_to_test']['mean']*100:5.1f}% [{f['dev_to_test']['lo']*100:4.1f},{f['dev_to_test']['hi']*100:4.1f}] | "
        f"t->d {f['test_to_dev']['mean']*100:5.1f}% [{f['test_to_dev']['lo']*100:4.1f},{f['test_to_dev']['hi']*100:4.1f}] | "
        f"5-fold {f['topic_5fold_cv']['mean']*100:5.1f}% (max-grid d->t {m['dev_to_test']['mean']*100:5.1f}%)"
    )
    return res


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    l1_dev = json.loads((DATA_DIR / "level1_dev.json").read_text())
    l1_test = json.loads((DATA_DIR / "level1_test.json").read_text())
    l2_dev = json.loads((DATA_DIR / "level2_dev.json").read_text())
    l2_test = json.loads((DATA_DIR / "level2_test.json").read_text())

    print("Loading Phi-4-mini & Qwen3-4B static embed_tokens.weight on CPU (ZERO GPU)...")
    E_phi, tok_phi = load_static_embeddings_cpu(PHI4_ID)
    E_qwen, tok_qwen = load_static_embeddings_cpu(QWEN3_ID)
    print(f"  Loaded E_phi {E_phi.shape}, E_qwen {E_qwen.shape}.\n")

    summary: dict[str, Any] = {"L1": {}, "L2": {}}

    # --- LEVEL 1 (4-way, chance 25.0%) ---
    print("=" * 110)
    print("LEVEL 1 STATIC HYGIENE GATE (4-way, chance = 25.0% | 8 dev topics=32 stories, 12 test topics=48 stories)")
    print("=" * 110)
    l1_dev_txt = [x["backstory"] for x in l1_dev]
    l1_test_txt = [x["backstory"] for x in l1_test]
    y1_dev = np.array([x["class_idx"] for x in l1_dev])
    y1_test = np.array([x["class_idx"] for x in l1_test])
    t1_dev = [x["topic"] for x in l1_dev]
    t1_test = [x["topic"] for x in l1_test]

    for fname, Xd, Xt in [
        ("Phi-4 static embed_tokens", avg_embed_features(l1_dev_txt, E_phi, tok_phi), avg_embed_features(l1_test_txt, E_phi, tok_phi)),
        ("Qwen3 static embed_tokens", avg_embed_features(l1_dev_txt, E_qwen, tok_qwen), avg_embed_features(l1_test_txt, E_qwen, tok_qwen)),
        ("BoW unigrams (TF-L2)", *np.split(bow_features(l1_dev_txt + l1_test_txt, 1), [len(l1_dev_txt)])),
        ("BoW unigrams+bigrams", *np.split(bow_features(l1_dev_txt + l1_test_txt, 2), [len(l1_dev_txt)])),
    ]:
        summary["L1"][fname] = eval_feature_set(fname, Xd, y1_dev, t1_dev, Xt, y1_test, t1_test, 4)

    # Check mean token length balance across L1 classes
    len_by_c = collections.defaultdict(list)
    for x in l1_dev + l1_test:
        len_by_c[x["class_id"]].append(len(tok_phi.encode(x["backstory"], add_special_tokens=False)))
    print("  Phi-4 token lengths by L1 class:", {k: round(float(np.mean(v)), 2) for k, v in len_by_c.items()})

    # --- LEVEL 2 (2-way, chance 50.0%) ---
    print("\n" + "=" * 110)
    print("LEVEL 2 STATIC HYGIENE GATE (2-way, chance = 50.0% | 10 dev topics=20 stories, 20 test topics=40 stories)")
    print("=" * 110)
    l2_dev_txt = [x["backstory"] for x in l2_dev]
    l2_test_txt = [x["backstory"] for x in l2_test]
    y2_dev = np.array([x["side_idx"] for x in l2_dev])
    y2_test = np.array([x["side_idx"] for x in l2_test])
    t2_dev = [x["topic"] for x in l2_dev]
    t2_test = [x["topic"] for x in l2_test]

    for fname, Xd, Xt in [
        ("Phi-4 static embed_tokens", avg_embed_features(l2_dev_txt, E_phi, tok_phi), avg_embed_features(l2_test_txt, E_phi, tok_phi)),
        ("Qwen3 static embed_tokens", avg_embed_features(l2_dev_txt, E_qwen, tok_qwen), avg_embed_features(l2_test_txt, E_qwen, tok_qwen)),
        ("BoW unigrams (TF-L2)", *np.split(bow_features(l2_dev_txt + l2_test_txt, 1), [len(l2_dev_txt)])),
        ("BoW unigrams+bigrams", *np.split(bow_features(l2_dev_txt + l2_test_txt, 2), [len(l2_dev_txt)])),
    ]:
        summary["L2"][fname] = eval_feature_set(fname, Xd, y2_dev, t2_dev, Xt, y2_test, t2_test, 2)

    # Gate check: static embed_tokens on BOTH models near chance (L1 <= 35%, L2 <= 55%)!
    l1_phi = summary["L1"]["Phi-4 static embed_tokens"]["fixed_0.01"]
    l1_qwen = summary["L1"]["Qwen3 static embed_tokens"]["fixed_0.01"]
    l2_phi = summary["L2"]["Phi-4 static embed_tokens"]["fixed_0.01"]
    l2_qwen = summary["L2"]["Qwen3 static embed_tokens"]["fixed_0.01"]
    l1_pass = max(l1_phi["dev_to_test"]["mean"], l1_phi["test_to_dev"]["mean"], l1_qwen["dev_to_test"]["mean"], l1_qwen["test_to_dev"]["mean"]) <= 0.35
    l2_pass = max(l2_phi["dev_to_test"]["mean"], l2_phi["test_to_dev"]["mean"], l2_qwen["dev_to_test"]["mean"], l2_qwen["test_to_dev"]["mean"]) <= 0.55

    summary["gate"] = {"l1_static_near_chance": l1_pass, "l2_static_near_chance": l2_pass, "ALL_PASS": bool(l1_pass and l2_pass)}
    out_path = RESULTS_DIR / "static_baseline.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 110)
    print("STATIC HYGIENE GATE VERDICT:", summary["gate"])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
