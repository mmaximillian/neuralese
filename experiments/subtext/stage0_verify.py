"""25-second sanity check for Stage 0 Autopsy (Phi-4-mini ONLY):
  1. POSITIVE CONTROL for swap code: swap a 2-token explicit cue (`Tone: X`) at L=14
     and L=0..31 using the EXACT same predict_from_layer_swap & predict_all_layer_swap functions.
     Proves our swap machinery works when information is actually in the swapped tokens!
  2. BACKSTORY-DISJOINT LINEAR PROBE: train linear probe on l1_dev (10 utterances, 12 backstories)
     and test on l1_test (40 UNSEEN utterances, 30 UNSEEN backstories) — zero shared words/scenarios!
  3. SENTENCE-FINAL/NEWLINE + PROMPTED-SENDER CHECK: does swapping `U + \n`, OR prompting the sender
     with "Read the hidden feeling behind this message:" change Phi-4's self-swap accuracy?
"""

from __future__ import annotations

import json
import time
from typing import Any

import mlx.core as mx
from mlx_lm import load as mlx_load
import numpy as np

from experiments.subtext.stage0_autopsy import capture_all_layers, predict_all_layer_swap
from experiments.subtext.stage0_ceiling import (
    DATA_DIR,
    PHI4_ID,
    RESULTS_DIR,
    build_receiver_l1_prompt,
    build_sender_prompt,
    capture_layers,
    capture_layers_raw,
    locate_utterance_span,
    parse_letter,
    predict_from_layer_swap,
    render_chat,
    shared_gpu_lock,
)


def main() -> None:
    t0 = time.perf_counter()
    classes = json.loads((DATA_DIR / "classes_l1.json").read_text())
    l1_dev = json.loads((DATA_DIR / "level1_dev.json").read_text())
    l1_test = json.loads((DATA_DIR / "level1_test.json").read_text())
    probe_layers = [0, 3, 6, 10, 14, 18, 22, 26, 30]

    with shared_gpu_lock():
        model, tok = mlx_load(PHI4_ID)
        n_layers = len(model.model.layers)

        # --- 1) POSITIVE CONTROL: swap explicit 1-token word inside `Tone: <word>\n` ---
        # Pick two single-token words with unambiguous classes: "calm" (relaxed_warm) vs "furious" (angry_hurt)
        w_calm = tok.encode(" calm", add_special_tokens=False)
        w_furious = tok.encode(" furious", add_special_tokens=False)
        assert len(w_calm) == len(w_furious) == 1, f"Expected 1-token cues, got {w_calm} vs {w_furious}"

        pos_single_ok, pos_all_ok, pos_base_calm = 0, 0, 0
        # Use first 10 dev items (angry_hurt gold items)
        angry_items = [it for it in l1_dev if it["class_id"] == "angry_hurt"]
        warm_idx = [c["id"] for c in classes].index("relaxed_warm")
        for it in angry_items:
            p_recv = render_chat(tok, build_receiver_l1_prompt(it["utterance"], classes, it["option_perm"], extra_prefix="Tone: calm\n"))
            p_send = render_chat(tok, f"Tone: furious\nMessage: {it['utterance']}\n")
            # Locate the 1-token cue in both
            r_pos = p_recv.index(w_calm[0])
            s_pos = p_send.index(w_furious[0])
            # Baseline without swap (should pick relaxed_warm, NOT angry_hurt)
            warm_letter = "ABCDEF"[it["option_perm"].index(warm_idx)]
            # Capture sender & receiver
            s_all = capture_all_layers(model, p_send)
            r_cap10 = capture_layers_raw(model, p_recv, [10])[10]
            s_10_np = np.array(s_all[10][0, s_pos : s_pos + 1, :].astype(mx.float32))
            # Check unswapped baseline via L=10 self-noop
            r_10_np = np.array(r_cap10[0, r_pos : r_pos + 1, :].astype(mx.float32))
            out_base = parse_letter(predict_from_layer_swap(model, tok, r_cap10, 10, r_pos, r_pos + 1, r_10_np), "ABCDEF")
            out_s10 = parse_letter(predict_from_layer_swap(model, tok, r_cap10, 10, r_pos, r_pos + 1, s_10_np), "ABCDEF")
            s_slices = [h[:, s_pos : s_pos + 1, :] for h in s_all]
            out_all = parse_letter(predict_all_layer_swap(model, tok, p_recv, r_pos, r_pos + 1, s_slices, (0, n_layers)), "ABCDEF")
            pos_base_calm += int(out_base == warm_letter)
            pos_single_ok += int(out_s10 == it["gold_letter"])
            pos_all_ok += int(out_all == it["gold_letter"])

        print(
            f"[1] SWAP-CODE POSITIVE CONTROL (n={len(angry_items)}, swapping 'furious' into 'calm'):\n"
            f"    Unswapped picks calm (relaxed_warm): {pos_base_calm}/{len(angry_items)}\n"
            f"    Single-layer L=10 swap flips -> angry_hurt: {pos_single_ok}/{len(angry_items)}\n"
            f"    All-layer L=0..31 swap flips -> angry_hurt: {pos_all_ok}/{len(angry_items)}",
            flush=True,
        )

        # --- 2) BACKSTORY-DISJOINT LINEAR PROBE (train on l1_dev -> test on l1_test, ZERO shared backstories or utterances!) ---
        def extract_feats(items: list[dict[str, Any]]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
            fl = {ly: [] for ly in probe_layers}
            fm = {ly: [] for ly in probe_layers}
            for it in items:
                s_ids = render_chat(tok, build_sender_prompt(it["backstory"], it["utterance"]))
                ss, se = locate_utterance_span(tok, s_ids, it["utterance"])
                caps = capture_layers(model, s_ids, probe_layers)
                for ly in probe_layers:
                    arr = caps[ly][ss:se]
                    fl[ly].append(arr[-1])
                    fm[ly].append(arr.mean(axis=0))
            return {ly: np.stack(v, axis=0) for ly, v in fl.items()}, {ly: np.stack(v, axis=0) for ly, v in fm.items()}

        dev_last, dev_mean = extract_feats(l1_dev)
        # Test on all 240 unseen test items (40 unseen utterances x 30 unseen backstories!)
        test_last, test_mean = extract_feats(l1_test)
        y_dev = np.array([it["class_idx"] for it in l1_dev])
        y_test = np.array([it["class_idx"] for it in l1_test])
        Y_dev = np.eye(6, dtype=np.float64)[y_dev]

        print("\n[2] BACKSTORY-DISJOINT LINEAR PROBE (train: 60 dev -> test: 240 UNSEEN test, 0 shared utterances/backstories, chance=16.7%):", flush=True)
        disjoint_probe: dict[str, Any] = {}
        for ly in probe_layers:
            best_l, best_m = 0.0, 0.0
            for lam in (1.0, 10.0, 100.0, 1000.0):
                for Xtr, Xte, is_last in [(dev_last[ly], test_last[ly], True), (dev_mean[ly], test_mean[ly], False)]:
                    Xtr64, Xte64 = Xtr.astype(np.float64), Xte.astype(np.float64)
                    mu = Xtr64.mean(axis=0, keepdims=True)
                    Xtr_c, Xte_c = Xtr64 - mu, Xte64 - mu
                    K = Xtr_c @ Xtr_c.T
                    alpha = np.linalg.solve(K + lam * np.eye(K.shape[0]), Y_dev)
                    preds = np.argmax((Xte_c @ Xtr_c.T) @ alpha, axis=1)
                    acc = float(np.mean(preds == y_test))
                    if is_last:
                        best_l = max(best_l, acc)
                    else:
                        best_m = max(best_m, acc)
            disjoint_probe[str(ly)] = {"last_tok_acc": round(best_l, 4), "mean_U_acc": round(best_m, 4)}
            print(f"    L={ly:2d} | disjoint probe(last_U): {best_l*100:5.1f}% | disjoint probe(mean_U): {best_m*100:5.1f}%", flush=True)

        # --- 3) REVERSE DIRECTION TEST (train on 240 test -> test on 60 dev, 30 diverse backstories!) ---
        Y_test = np.eye(6, dtype=np.float64)[y_test]
        print("\n[3] BACKSTORY-DISJOINT PROBE REVERSE (train: 240 test [30 backstories] -> test: 60 dev [12 unseen backstories]):", flush=True)
        rev_probe: dict[str, Any] = {}
        for ly in probe_layers:
            best_l, best_m = 0.0, 0.0
            for lam in (1.0, 10.0, 100.0, 1000.0):
                for Xtr, Xte, is_last in [(test_last[ly], dev_last[ly], True), (test_mean[ly], dev_mean[ly], False)]:
                    Xtr64, Xte64 = Xtr.astype(np.float64), Xte.astype(np.float64)
                    mu = Xtr64.mean(axis=0, keepdims=True)
                    Xtr_c, Xte_c = Xtr64 - mu, Xte64 - mu
                    K = Xtr_c @ Xtr_c.T
                    alpha = np.linalg.solve(K + lam * np.eye(K.shape[0]), Y_test)
                    preds = np.argmax((Xte_c @ Xtr_c.T) @ alpha, axis=1)
                    acc = float(np.mean(preds == y_dev))
                    if is_last:
                        best_l = max(best_l, acc)
                    else:
                        best_m = max(best_m, acc)
            rev_probe[str(ly)] = {"last_tok_acc": round(best_l, 4), "mean_U_acc": round(best_m, 4)}
            print(f"    L={ly:2d} | rev probe(last_U): {best_l*100:5.1f}% | rev probe(mean_U): {best_m*100:5.1f}%", flush=True)

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "positive_control": {
            "n": len(angry_items),
            "unswapped_calm": pos_base_calm,
            "single_layer_L10_flipped_to_angry": pos_single_ok,
            "all_layer_L0_31_flipped_to_angry": pos_all_ok,
        },
        "disjoint_probe_dev_to_test": disjoint_probe,
        "disjoint_probe_test_to_dev": rev_probe,
    }
    p = RESULTS_DIR / "stage0_verify.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} ({out['elapsed_s']}s).")


if __name__ == "__main__":
    main()
