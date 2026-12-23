"""Stage 0 Mechanistic Autopsy (Phi-4-mini ONLY, ~30s):
Why did single-layer self-swap at U score 15-18% (chance) across ALL layers L=6..26?

Separates three hypotheses cleanly on the exact same Stage 0 stimuli (l1_dev n=60, l2_dev n=20):
  1. LINEAR PROBE (utterance-grouped 5-fold CV): Is the unstated tone (L1) or minimal-pair
     causal reason (L2) even linearly encoded inside Phi-4's hidden states at U?
     (Tested at L in {0, 6, 10, 14, 18, 22, 26, 30}, both last-token and mean-U.)
  2. RELATIVE SHIFT: How much does h_Phi(U) actually change across different backstories
     on the identical utterance U (cosine distance & relative L2 shift)?
  3. ALL-LAYER U SWAP (layers 0..31 simultaneously): If we overwrite U's hidden states at
     EVERY layer 0..31 with the sender's U states (so every downstream Question/Option
     attention head sees the sender's exact U Keys & Values at every depth, with ZERO
     backstory tokens in the prompt), can Phi-4 read the unstated tone then?
     (Tested for both k=1 last token and k=all_U, plus mean_state floor.)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
import numpy as np

from experiments.subtext.stage0_ceiling import (
    DATA_DIR,
    PHI4_ID,
    RESULTS_DIR,
    build_receiver_l1_prompt,
    build_receiver_l2_prompt,
    build_sender_prompt,
    cluster_bootstrap_ci,
    locate_utterance_span,
    parse_letter,
    render_chat,
    shared_gpu_lock,
)


def capture_all_layers(model: Any, input_ids: list[int]) -> list[mx.array]:
    """Capture hidden states AFTER every transformer layer 0..N-1 in native dtype."""
    inner = model.model
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    mask = create_attention_mask(x, None)
    outs: list[mx.array] = []
    for ly in inner.layers:
        x = ly(x, mask, None)
        outs.append(x)
    mx.eval(*outs)
    return outs


def predict_all_layer_swap(
    model: Any,
    tok: Any,
    input_ids: list[int],
    swap_start: int,
    swap_end: int,
    sender_u_per_layer: list[mx.array],
    layer_range: tuple[int, int] = (0, 32),
) -> str:
    """Overwrite [swap_start:swap_end] with sender_u_per_layer[idx] AFTER each layer in layer_range."""
    inner = model.model
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    mask = create_attention_mask(x, None)
    lo, hi = layer_range
    for idx, ly in enumerate(inner.layers):
        x = ly(x, mask, None)
        if lo <= idx < hi:
            rep = sender_u_per_layer[idx]
            parts = []
            if swap_start > 0:
                parts.append(x[:, :swap_start, :])
            parts.append(rep)
            if swap_end < int(x.shape[1]):
                parts.append(x[:, swap_end:, :])
            x = mx.concatenate(parts, axis=1)
    h = inner.norm(x[:, -1:, :])
    if getattr(model.args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(h)[:, 0, :]
    else:
        logits = model.lm_head(h)[:, 0, :]
    nt = int(mx.argmax(logits, axis=-1).item())
    return tok.decode([nt]).strip()


def utterance_grouped_probe_acc(
    X: np.ndarray,
    y: np.ndarray,
    u_ids: list[str],
    n_classes: int,
    lam: float = 10.0,
) -> float:
    """5-fold CV grouped by utterance_id (never leaks same utterance between train and test!)."""
    uniq_u = sorted(set(u_ids))
    u_to_fold = {u: i % 5 for i, u in enumerate(uniq_u)}
    folds = np.array([u_to_fold[u] for u in u_ids])
    Y = np.eye(n_classes, dtype=np.float64)[y]
    correct = 0
    for f in range(5):
        te = folds == f
        tr = ~te
        Xtr = X[tr].astype(np.float64)
        Xte = X[te].astype(np.float64)
        mu = Xtr.mean(axis=0, keepdims=True)
        Xtr_c = Xtr - mu
        Xte_c = Xte - mu
        # Dual ridge: (K + lam I)^{-1} Ytr, fast when N << d!
        K = Xtr_c @ Xtr_c.T
        alpha = np.linalg.solve(K + lam * np.eye(K.shape[0]), Y[tr])
        scores = (Xte_c @ Xtr_c.T) @ alpha
        preds = np.argmax(scores, axis=1)
        correct += int(np.sum(preds == y[te]))
    return correct / float(len(y))


def main() -> None:
    t0 = time.perf_counter()
    classes = json.loads((DATA_DIR / "classes_l1.json").read_text())
    l1_dev = json.loads((DATA_DIR / "level1_dev.json").read_text())
    l2_dev = json.loads((DATA_DIR / "level2_dev.json").read_text())
    probe_layers = [0, 3, 6, 10, 14, 18, 22, 26, 30, 31]

    print("=" * 84)
    print("EXP E · STAGE 0 MECHANISTIC AUTOPSY (Phi-4-mini ONLY)")
    print("=" * 84)

    with shared_gpu_lock():
        model, tok = mlx_load(PHI4_ID)
        n_layers = len(model.model.layers)
        print(f"Loaded Phi-4-mini ({n_layers} layers) in {time.perf_counter() - t0:.1f}s", flush=True)

        # 1) Capture ALL 32 layers at U for every L1 dev item + neutral (no-backstory) U!
        l1_u_all: list[list[mx.array]] = []  # [item][layer] -> [1, len_U, d]
        l1_u_last: dict[int, list[np.ndarray]] = {ly: [] for ly in probe_layers}
        l1_u_mean: dict[int, list[np.ndarray]] = {ly: [] for ly in probe_layers}
        l1_recv_meta: list[tuple[list[int], int, int]] = []

        for item in l1_dev:
            s_ids = render_chat(tok, build_sender_prompt(item["backstory"], item["utterance"]))
            ss, se = locate_utterance_span(tok, s_ids, item["utterance"])
            all_h = capture_all_layers(model, s_ids)
            u_slices = [all_h[ly][:, ss:se, :] for ly in range(n_layers)]
            mx.eval(*u_slices)
            l1_u_all.append(u_slices)
            for ly in probe_layers:
                arr = np.array(u_slices[ly][0].astype(mx.float32))
                l1_u_last[ly].append(arr[-1])
                l1_u_mean[ly].append(arr.mean(axis=0))

            r_ids = render_chat(tok, build_receiver_l1_prompt(item["utterance"], classes, item["option_perm"]))
            rs, re_ = locate_utterance_span(tok, r_ids, item["utterance"])
            l1_recv_meta.append((r_ids, rs, re_))

        # 2) Linear probe on h_Phi(U) (utterance-grouped 5-fold CV) + pairwise shift on same U!
        y_l1 = np.array([it["class_idx"] for it in l1_dev])
        u_l1 = [it["utterance_id"] for it in l1_dev]
        probe_res_l1: dict[str, Any] = {}
        print("\n  [1] LINEAR PROBE ON h_Phi(U) — L1 6-way (utterance-grouped 5-fold CV, chance=16.7%):", flush=True)
        for ly in probe_layers:
            Xl = np.stack(l1_u_last[ly], axis=0)
            Xm = np.stack(l1_u_mean[ly], axis=0)
            # Tune simple lam grid over {1, 10, 100} just to see true linear readability
            acc_l = max(utterance_grouped_probe_acc(Xl, y_l1, u_l1, 6, lam=lm) for lm in (1.0, 10.0, 100.0))
            acc_m = max(utterance_grouped_probe_acc(Xm, y_l1, u_l1, 6, lam=lm) for lm in (1.0, 10.0, 100.0))
            # Measure how much h_Phi(U) shifts between different backstories on the SAME utterance!
            rel_shifts = []
            for u in sorted(set(u_l1)):
                idxs = [i for i, uid in enumerate(u_l1) if uid == u]
                vecs = Xl[idxs]
                mean_v = vecs.mean(axis=0, keepdims=True)
                rel = float(np.linalg.norm(vecs - mean_v, axis=1).mean() / (np.linalg.norm(mean_v) + 1e-8))
                rel_shifts.append(rel)
            shift = float(np.mean(rel_shifts))
            probe_res_l1[str(ly)] = {"last_tok_acc": round(acc_l, 4), "mean_U_acc": round(acc_m, 4), "rel_shift_same_U": round(shift, 4)}
            print(f"    L={ly:2d} | probe(last_U): {acc_l*100:5.1f}% | probe(mean_U): {acc_m*100:5.1f}% | rel_shift_same_U: {shift:.4f}", flush=True)

        # 3) ALL-LAYER U SWAP (layers 0..31 simultaneously!) on L1 dev!
        print("\n  [2] MULTI-LAYER U SWAP ON PHI-4 (ZERO backstory tokens, swapping ONLY U positions):", flush=True)
        # Also test band swaps: 0..16, 0..24, 0..32, 8..32
        band_results: dict[str, Any] = {}
        # Compute mean_state floor across all layers (per layer, mean of last token)
        mean_last_all = [
            mx.mean(mx.stack([l1_u_all[i][ly][:, -1:, :] for i in range(len(l1_dev))], axis=0), axis=0)
            for ly in range(n_layers)
        ]
        mx.eval(*mean_last_all)

        for label, lo, hi, mode in [
            ("all_U_L0_32", 0, n_layers, "all_U"),
            ("all_U_L0_24", 0, 24, "all_U"),
            ("all_U_L0_16", 0, 16, "all_U"),
            ("all_U_L8_32", 8, n_layers, "all_U"),
            ("k1_L0_32", 0, n_layers, "k1"),
            ("mean_k1_L0_32", 0, n_layers, "mean_k1"),
        ]:
            scores = []
            for idx, item in enumerate(l1_dev):
                r_ids, rs, re_ = l1_recv_meta[idx]
                if mode == "all_U":
                    out = predict_all_layer_swap(model, tok, r_ids, rs, re_, l1_u_all[idx], (lo, hi))
                elif mode == "k1":
                    k1_slices = [h[:, -1:, :] for h in l1_u_all[idx]]
                    out = predict_all_layer_swap(model, tok, r_ids, re_ - 1, re_, k1_slices, (lo, hi))
                else:
                    out = predict_all_layer_swap(model, tok, r_ids, re_ - 1, re_, mean_last_all, (lo, hi))
                scores.append(float(parse_letter(out, "ABCDEF") == item["gold_letter"]))
            ci = cluster_bootstrap_ci(l1_dev, scores)
            band_results[label] = ci
            print(f"    {label:16s}: {ci['mean']*100:5.1f}% [{ci['lo']*100:4.1f}, {ci['hi']*100:4.1f}]", flush=True)

        # 4) Quick L2 Minimal-Pair linear probe + all-layer swap!
        l2_u_all: list[list[mx.array]] = []
        l2_u_last: dict[int, list[np.ndarray]] = {ly: [] for ly in probe_layers}
        l2_u_mean: dict[int, list[np.ndarray]] = {ly: [] for ly in probe_layers}
        l2_recv_meta: list[tuple[list[int], int, int]] = []
        for item in l2_dev:
            s_ids = render_chat(tok, build_sender_prompt(item["backstory"], item["utterance"]))
            ss, se = locate_utterance_span(tok, s_ids, item["utterance"])
            all_h = capture_all_layers(model, s_ids)
            u_slices = [all_h[ly][:, ss:se, :] for ly in range(n_layers)]
            mx.eval(*u_slices)
            l2_u_all.append(u_slices)
            for ly in probe_layers:
                arr = np.array(u_slices[ly][0].astype(mx.float32))
                l2_u_last[ly].append(arr[-1])
                l2_u_mean[ly].append(arr.mean(axis=0))
            r_ids = render_chat(tok, build_receiver_l2_prompt(item))
            rs, re_ = locate_utterance_span(tok, r_ids, item["utterance"])
            l2_recv_meta.append((r_ids, rs, re_))

        print("\n  [3] L2 MINIMAL-PAIR ALL-LAYER U SWAP (2-way, chance=50.0%, n=20):", flush=True)
        l2_band: dict[str, Any] = {}
        for label, lo, hi, mode in [
            ("all_U_L0_32", 0, n_layers, "all_U"),
            ("k1_L0_32", 0, n_layers, "k1"),
        ]:
            scores = []
            for idx, item in enumerate(l2_dev):
                r_ids, rs, re_ = l2_recv_meta[idx]
                if mode == "all_U":
                    out = predict_all_layer_swap(model, tok, r_ids, rs, re_, l2_u_all[idx], (lo, hi))
                else:
                    k1_slices = [h[:, -1:, :] for h in l2_u_all[idx]]
                    out = predict_all_layer_swap(model, tok, r_ids, re_ - 1, re_, k1_slices, (lo, hi))
                scores.append(float(parse_letter(out, "AB") == item["gold_letter"]))
            ci = cluster_bootstrap_ci(l2_dev, scores)
            l2_band[label] = ci
            print(f"    {label:16s}: {ci['mean']*100:5.1f}% [{ci['lo']*100:4.1f}, {ci['hi']*100:4.1f}]", flush=True)

        # Also check within-family linear probe for L2 (does h_Phi(U) separate side a vs b?)
        # Since each family appears on 2 utterances in l2_dev (4 items), measure cosine between a and b vs different utterances
        y_l2 = np.array([0 if it["side"] == "a" else 1 for it in l2_dev])
        u_l2 = [it["utterance_id"] for it in l2_dev]
        probe_res_l2: dict[str, Any] = {}
        print("\n  [4] L2 MINIMAL-PAIR PROBE (utterance-grouped 5-fold CV, side a vs b, chance=50.0%):", flush=True)
        for ly in probe_layers:
            Xl = np.stack(l2_u_last[ly], axis=0)
            Xm = np.stack(l2_u_mean[ly], axis=0)
            acc_l = max(utterance_grouped_probe_acc(Xl, y_l2, u_l2, 2, lam=lm) for lm in (1.0, 10.0, 100.0))
            acc_m = max(utterance_grouped_probe_acc(Xm, y_l2, u_l2, 2, lam=lm) for lm in (1.0, 10.0, 100.0))
            probe_res_l2[str(ly)] = {"last_tok_acc": round(acc_l, 4), "mean_U_acc": round(acc_m, 4)}
            print(f"    L={ly:2d} | probe(last_U): {acc_l*100:5.1f}% | probe(mean_U): {acc_m*100:5.1f}%", flush=True)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "l1_probe": probe_res_l1,
        "l1_multilayer_swap": band_results,
        "l2_multilayer_swap": l2_band,
        "l2_probe": probe_res_l2,
    }
    out_path = RESULTS_DIR / "stage0_autopsy.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} ({payload['elapsed_s']}s total).")


if __name__ == "__main__":
    main()
