"""Phase 3D: Bidirectional Multi-Hop Cycle-Consistency & Contractive Attractor Trainer.

Breaks the Analog Drift Barrier discovered in Experiment 3C by jointly fine-tuning
ONLY the two lightweight 14M-param bridges (`B_fwd: Qwen3 -> Phi-4` and
`B_rev: Phi-4 -> Qwen3`) while keeping BOTH 4B backbones and their Reading LoRAs
100% frozen!

Training objectives (all RMS-normalized & scale-invariant across Qwen3's 0.0224 RMS
and Phi-4's 0.1758 RMS):
  1. 1-Hop Anchor Preservation:
       B_fwd(E_q, H_q) ≈ P0_ref (preserves Phase 2B 1-hop Q&A, Fusion, Wiretap!)
       B_rev(E_p, H_p) ≈ Q0_ref (preserves Phase 3 Reverse 1-hop Q&A/Recon!)
  2. Multi-Hop Bidirectional Fixed-Point Cycle-Consistency (unrolled 2-4 hops):
       Qwen3-origin (s=1): E_q -> P0 -> P1 (≈ E_q) -> P2 (≈ P0_ref) -> P3 (≈ E_q) -> P4 (≈ P0_ref)
       Phi-4-origin (s=1): E_p -> Q0 -> Q1 (≈ E_p) -> Q2 (≈ Q0_ref) -> Q3 (≈ E_p) -> Q4 (≈ Q0_ref)
       Compressed   (s=2): E_q --(s=2)--> P0_s2 -> P1_s2 -> P2_s2 (≈ P0_s2_ref) -> P3_s2 -> P4_s2 (≈ P0_s2_ref)
  3. Contractive Denoising Perturbation (Banach Fixed-Point Attractor):
       Injects small relative isotropic jitter (σ ∈ [0.03, 0.12] · rms) onto intermediate
       relayed packets so both bridges actively pull perturbed states BACK onto the
       exact semantic manifold — turning continuous neuralese into an error-correcting
       analog repeater across 10+ cross-vendor hops!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

from .bridge import rms_normalize
from .data import OAKRIDGE_PASSAGE, VOYAGER_PASSAGE, format_sender_input, load_squad_mixture, rouge_l_f1
from .models import DualModelConfig, NeuraleseSystem
from .telephone import fact_retention, run_neuralese_telephone

ROOT_DIR = Path(__file__).resolve().parents[2]
FWD_SRC = ROOT_DIR / "checkpoints" / "phase2b_full" / "best"
REV_SRC = ROOT_DIR / "checkpoints" / "phase3_reverse_phi4_qwen3" / "best"
FWD_OUT = ROOT_DIR / "checkpoints" / "phase3_cycle_fwd" / "best"
REV_OUT = ROOT_DIR / "checkpoints" / "phase3_cycle_rev" / "best"


def load_system_for_cycle(ckpt_dir: Path) -> NeuraleseSystem:
    cfg_raw = json.loads((ckpt_dir / "config.json").read_text())
    cfg = DualModelConfig(**cfg_raw)
    cfg.grad_checkpoint = False
    sys = NeuraleseSystem.from_pretrained(cfg)
    sys.load_trainable(ckpt_dir)
    # Keep backbones + Receiver Reading LoRAs 100% frozen; only train the 14M bridge!
    sys.sender.freeze()
    sys.receiver.freeze()
    return sys


def save_updated_bridge(src_ckpt: Path, dst_ckpt: Path, system: NeuraleseSystem) -> None:
    """Save updated bridge weights while preserving 100% of original Reading LoRA weights."""
    dst_ckpt.mkdir(parents=True, exist_ok=True)
    weights = dict(mx.load(str(src_ckpt / "adapter.safetensors")))
    bridge_flat = dict(tree_flatten(system.bridge.parameters()))
    for k, v in bridge_flat.items():
        weights[f"bridge.{k}"] = v
    mx.save_safetensors(str(dst_ckpt / "adapter.safetensors"), weights)
    shutil.copy2(src_ckpt / "config.json", dst_ckpt / "config.json")


def scale_invariant_match(pred: mx.array, target: mx.array, target_rms: float) -> mx.array:
    """Scale-invariant MSE + Cosine distance matching both direction and exact manifold RMS."""
    p = pred.astype(mx.float32)
    t = mx.stop_gradient(target.astype(mx.float32))
    # Direction match (cosine loss)
    p_u = p / (mx.sqrt(mx.sum(p * p, axis=-1, keepdims=True)) + 1e-6)
    t_u = t / (mx.sqrt(mx.sum(t * t, axis=-1, keepdims=True)) + 1e-6)
    cos_loss = mx.mean(1.0 - mx.sum(p_u * t_u, axis=-1))
    # Relative RMS-normalized MSE
    inv_rms = 1.0 / max(target_rms, 1e-4)
    mse_loss = mx.mean(((p - t) * inv_rms) ** 2)
    return 2.0 * cos_loss + mse_loss


class JointBridgePair(nn.Module):
    """Thin trainable wrapper owning references to both 14M bridges."""

    def __init__(self, fwd_bridge: nn.Module, rev_bridge: nn.Module) -> None:
        super().__init__()
        self.fwd = fwd_bridge
        self.rev = rev_bridge


def quick_10hop_probe(fwd: NeuraleseSystem, rev: NeuraleseSystem) -> dict[str, float]:
    """Fast 10-hop Voyager + Oakridge check during training."""
    v_facts = ["1977", "voyager", "12", "gold", "carl sagan", "55", "90", "bach", "115", "billion"]
    o_facts = ["oakridge", "2027", "14,800", "16%", "12,432", "tuesday", "2:00"]

    v_s1, _ = run_neuralese_telephone(fwd, rev, VOYAGER_PASSAGE, n_hops=10, initial_stride=1)
    o_s1, _ = run_neuralese_telephone(fwd, rev, OAKRIDGE_PASSAGE, n_hops=10, initial_stride=1)
    v_s2, _ = run_neuralese_telephone(fwd, rev, VOYAGER_PASSAGE, n_hops=10, initial_stride=2)

    m = {
        "voy_s1_h0_rl": rouge_l_f1(v_s1[0], VOYAGER_PASSAGE),
        "voy_s1_h5_rl": rouge_l_f1(v_s1[5], VOYAGER_PASSAGE),
        "voy_s1_h10_rl": rouge_l_f1(v_s1[10], VOYAGER_PASSAGE),
        "voy_s1_h10_facts": fact_retention(v_s1[10], v_facts),
        "oak_s1_h10_rl": rouge_l_f1(o_s1[10], OAKRIDGE_PASSAGE),
        "oak_s1_h10_facts": fact_retention(o_s1[10], o_facts),
        "voy_s2_h10_rl": rouge_l_f1(v_s2[10], VOYAGER_PASSAGE),
        "voy_s2_h10_facts": fact_retention(v_s2[10], v_facts),
    }
    print(
        f"  [10-Hop Probe] Voyager s=1: H0={m['voy_s1_h0_rl']:.2f} -> H5={m['voy_s1_h5_rl']:.2f} -> "
        f"H10={m['voy_s1_h10_rl']:.2f} ({m['voy_s1_h10_facts']*100:.0f}% facts) | "
        f"Oakridge s=1 H10={m['oak_s1_h10_rl']:.2f} ({m['oak_s1_h10_facts']*100:.0f}% facts) | "
        f"Voyager s=2 H10={m['voy_s2_h10_rl']:.2f} ({m['voy_s2_h10_facts']*100:.0f}% facts)",
        flush=True,
    )
    print(f"    Voyager s=1 Hop 10 -> {v_s1[10][:160]!r}", flush=True)
    print(f"    Oakridge s=1 Hop 10 -> {o_s1[10][:160]!r}", flush=True)
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3D Cycle-Consistency Joint Bridge Trainer")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-fwd", type=float, default=1.2e-4, help="LR for B_fwd (Phi-4 target RMS=0.176)")
    parser.add_argument("--lr-rev", type=float, default=2.0e-5, help="LR for B_rev (Qwen3 target RMS=0.0224)")
    parser.add_argument("--unroll-hops", type=int, default=4, help="Number of unrolled cross-vendor hops per step")
    parser.add_argument("--noise-std", type=float, default=0.06, help="Relative contractive denoising jitter")
    parser.add_argument("--n-passages", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=70)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    print("=" * 84)
    print("PHASE 3D · MULTI-HOP CYCLE-CONSISTENCY & CONTRACTIVE ATTRACTOR TRAINING")
    print(f"Steps={args.steps} × accum={args.grad_accum} | hops={args.unroll_hops} | lr_fwd={args.lr_fwd} | lr_rev={args.lr_rev}")
    print("=" * 84)
    t0 = time.perf_counter()

    # Load active trainable systems + frozen reference snapshots for exact 1-hop anchor preservation
    fwd = load_system_for_cycle(FWD_SRC)
    rev = load_system_for_cycle(REV_SRC)
    rms_phi = fwd.bridge.receiver_embed_rms
    rms_qwen = rev.bridge.receiver_embed_rms

    # Keep frozen copies of initial bridge weights to compute P0_ref / Q0_ref without extra 4B models!
    fwd_init_weights = {k: mx.array(v) for k, v in tree_flatten(fwd.bridge.parameters())}
    rev_init_weights = {k: mx.array(v) for k, v in tree_flatten(rev.bridge.parameters())}
    mx.eval(*fwd_init_weights.values(), *rev_init_weights.values())

    # Lightweight standalone frozen reference bridges (only 28M params total!)
    from .bridge import StridedRosettaBridge
    from mlx.utils import tree_unflatten

    fwd_ref = StridedRosettaBridge(
        fwd.d_sender, fwd.d_receiver, fwd.bridge.rosetta_matrix, rms_phi, fwd.config.d_pack, fwd.config.bridge_heads
    )
    fwd_ref.update(tree_unflatten(list(fwd_init_weights.items())))
    fwd_ref.freeze()

    rev_ref = StridedRosettaBridge(
        rev.d_sender, rev.d_receiver, rev.bridge.rosetta_matrix, rms_qwen, rev.config.d_pack, rev.config.bridge_heads
    )
    rev_ref.update(tree_unflatten(list(rev_init_weights.items())))
    rev_ref.freeze()
    mx.eval(fwd_ref.parameters(), rev_ref.parameters())

    print(f"Loaded both systems + frozen reference bridges in {time.perf_counter() - t0:.1f}s")

    # Collect diverse SQuAD passages (30..100 tokens)
    train_all, _, _ = load_squad_mixture(
        fwd.sender_tokenizer,
        n_train_qa=10,
        n_train_recon=args.n_passages,
        n_val_qa=10,
        n_val_recon=5,
        max_passage_tokens=96,
        seed=args.seed,
    )
    passages = [s.passage for s in train_all if s.task == "recon"]
    rng.shuffle(passages)
    print(f"Loaded {len(passages):,} unique SQuAD passages for multi-hop cycle training.")

    print("\n--- Step 0 (Uncoupled Baseline 10-Hop Probe) ---")
    quick_10hop_probe(fwd, rev)

    pair = JointBridgePair(fwd.bridge, rev.bridge)

    # Separate scale-matched optimizers (critical because Phi-4 RMS=0.176 vs Qwen3 RMS=0.0224!)
    def _make_sched(peak_lr: float) -> Any:
        warm = optim.linear_schedule(peak_lr * 0.05, peak_lr, 20)
        cos = optim.cosine_decay(peak_lr, max(1, args.steps - 20), end=peak_lr * 0.08)
        return optim.join_schedules([warm, cos], [20])

    opt_fwd = optim.AdamW(learning_rate=_make_sched(args.lr_fwd), weight_decay=0.01)
    opt_rev = optim.AdamW(learning_rate=_make_sched(args.lr_rev), weight_decay=0.01)

    def cycle_loss_qwen_origin(
        bridges: JointBridgePair,
        e_q0: mx.array,
        h_q0: mx.array,
        p0_ref: mx.array,
        h_hops: list[mx.array],
        noises: list[mx.array],
        init_stride: int,
    ) -> mx.array:
        """Unrolled multi-hop cycle starting in Qwen3 space (s=1 or s=2).

        Hop 0: Qwen3 -> Phi-4 (`p0`, anchored to `p0_ref`)
        Hop 1: Phi-4 -> Qwen3 (`p1`, anchored to `e_q0` when s=1!)
        Hop 2: Qwen3 -> Phi-4 (`p2`, anchored to `p0_ref`!)
        Hop 3: Phi-4 -> Qwen3 (`p3`, anchored to `e_q0` when s=1, or `stop_grad(p1)` when s=2!)
        Hop 4: Qwen3 -> Phi-4 (`p4`, anchored to `p0_ref`!)
        """
        p0, _ = bridges.fwd(e_q0, h_q0, stride=init_stride)
        p0_n = rms_normalize(p0) * rms_phi
        loss = 1.5 * scale_invariant_match(p0, p0_ref, rms_phi)

        cur = p0_n
        p1_target: mx.array | None = (
            mx.stop_gradient(rms_normalize(e_q0.astype(mx.float32)) * rms_qwen) if init_stride == 1 else None
        )

        for idx, (h_cur, eps) in enumerate(zip(h_hops, noises)):
            hop = idx + 1
            if hop % 2 == 1:
                # Odd hop: Phi-4 -> Qwen3 (with contractive noise on input!)
                cur_noisy = rms_normalize(cur + eps * rms_phi) * rms_phi
                nxt, _ = bridges.rev(cur_noisy, h_cur, stride=1)
                nxt_n = rms_normalize(nxt) * rms_qwen
                if p1_target is not None:
                    loss = loss + scale_invariant_match(nxt_n, p1_target, rms_qwen)
                else:
                    # For s=2, lock hop 1 as the odd-hop fixed point for hops 3, 5...
                    p1_target = mx.stop_gradient(nxt_n)
                cur = nxt_n
            else:
                # Even hop: Qwen3 -> Phi-4 (with contractive noise on input!)
                cur_noisy = rms_normalize(cur + eps * rms_qwen) * rms_qwen
                nxt, _ = bridges.fwd(cur_noisy, h_cur, stride=1)
                nxt_n = rms_normalize(nxt) * rms_phi
                # Weight later hops slightly higher to crush long-horizon drift!
                w_hop = 1.2 if hop == 2 else 1.6
                loss = loss + w_hop * scale_invariant_match(nxt_n, p0_ref, rms_phi)
                cur = nxt_n

        return loss / float(len(h_hops) + 1)

    def cycle_loss_phi_origin(
        bridges: JointBridgePair,
        e_p0: mx.array,
        h_p0: mx.array,
        q0_ref: mx.array,
        h_hops: list[mx.array],
        noises: list[mx.array],
    ) -> mx.array:
        """Symmetric unrolled multi-hop cycle starting in Phi-4 space (s=1)."""
        q0, _ = bridges.rev(e_p0, h_p0, stride=1)
        q0_n = rms_normalize(q0) * rms_qwen
        loss = 1.5 * scale_invariant_match(q0, q0_ref, rms_qwen)

        cur = q0_n
        for idx, (h_cur, eps) in enumerate(zip(h_hops, noises)):
            hop = idx + 1
            if hop % 2 == 1:
                # Odd hop: Qwen3 -> Phi-4 -> must recover exact e_p0!
                cur_noisy = rms_normalize(cur + eps * rms_qwen) * rms_qwen
                nxt, _ = bridges.fwd(cur_noisy, h_cur, stride=1)
                nxt_n = rms_normalize(nxt) * rms_phi
                loss = loss + (1.2 if hop == 1 else 1.6) * scale_invariant_match(nxt_n, e_p0, rms_phi)
                cur = nxt_n
            else:
                # Even hop: Phi-4 -> Qwen3 -> must recover exact q0_ref!
                cur_noisy = rms_normalize(cur + eps * rms_phi) * rms_phi
                nxt, _ = bridges.rev(cur_noisy, h_cur, stride=1)
                nxt_n = rms_normalize(nxt) * rms_qwen
                loss = loss + 1.4 * scale_invariant_match(nxt_n, q0_ref, rms_qwen)
                cur = nxt_n

        return loss / float(len(h_hops) + 1)

    val_and_grad_q = nn.value_and_grad(pair, cycle_loss_qwen_origin)
    val_and_grad_p = nn.value_and_grad(pair, cycle_loss_phi_origin)

    best_score = -1.0
    p_idx = 0
    run_loss = 0.0
    train_t0 = time.perf_counter()

    print(f"\n--- Starting Cycle-Consistency Training ({args.steps} steps) ---")
    for step in range(1, args.steps + 1):
        st = time.perf_counter()
        accum_fwd = None
        accum_rev = None
        step_l = 0.0

        for micro in range(args.grad_accum):
            if p_idx >= len(passages):
                rng.shuffle(passages)
                p_idx = 0
            text = passages[p_idx]
            p_idx += 1

            # Mix: 50% Qwen-origin s=1, 25% Phi4-origin s=1, 25% Qwen-origin s=2
            mode_r = rng.random()
            n_hops = args.unroll_hops
            sigma = args.noise_std * (0.5 + rng.random())  # random jitter in [0.5σ, 1.5σ]

            if mode_r < 0.75:
                init_stride = 1 if mode_r < 0.50 else 2
                q_ids = mx.array([fwd.sender_tokenizer.encode(format_sender_input(text), add_special_tokens=False)], dtype=mx.int32)
                e_q0, h_q0 = fwd.encode_sender_states(q_ids)
                p0_ref, _ = fwd_ref(e_q0, h_q0, stride=init_stride)
                p0_ref = mx.stop_gradient(rms_normalize(p0_ref) * rms_phi)

                # Precompute frozen LLM contextual hidden states along the current multi-hop rollout!
                # (Zero backprop through 4B backbones -> 50x faster; bridges learn to denoise with live H!)
                cur, _ = pair.fwd(e_q0, h_q0, stride=init_stride)
                cur = rms_normalize(cur) * rms_phi
                h_hops: list[mx.array] = []
                noises: list[mx.array] = []
                for hop in range(1, n_hops + 1):
                    if hop % 2 == 1:
                        eps = mx.random.normal(cur.shape) * sigma
                        cur_n = rms_normalize(cur + eps * rms_phi) * rms_phi
                        _, h_cur = rev.encode_sender_from_embeddings(cur_n)
                        nxt, _ = pair.rev(cur_n, h_cur, stride=1)
                        cur = rms_normalize(nxt) * rms_qwen
                    else:
                        eps = mx.random.normal(cur.shape) * sigma
                        cur_n = rms_normalize(cur + eps * rms_qwen) * rms_qwen
                        _, h_cur = fwd.encode_sender_from_embeddings(cur_n)
                        nxt, _ = pair.fwd(cur_n, h_cur, stride=1)
                        cur = rms_normalize(nxt) * rms_phi
                    h_hops.append(mx.stop_gradient(h_cur))
                    noises.append(eps)
                mx.eval(e_q0, h_q0, p0_ref, *h_hops, *noises)

                loss, grads = val_and_grad_q(pair, e_q0, h_q0, p0_ref, h_hops, noises, init_stride)
            else:
                p_ids = mx.array([rev.sender_tokenizer.encode(format_sender_input(text), add_special_tokens=False)], dtype=mx.int32)
                e_p0, h_p0 = rev.encode_sender_states(p_ids)
                e_p0_n = mx.stop_gradient(rms_normalize(e_p0.astype(mx.float32)) * rms_phi)
                q0_ref, _ = rev_ref(e_p0, h_p0, stride=1)
                q0_ref = mx.stop_gradient(rms_normalize(q0_ref) * rms_qwen)

                cur, _ = pair.rev(e_p0, h_p0, stride=1)
                cur = rms_normalize(cur) * rms_qwen
                h_hops = []
                noises = []
                for hop in range(1, n_hops + 1):
                    if hop % 2 == 1:
                        eps = mx.random.normal(cur.shape) * sigma
                        cur_n = rms_normalize(cur + eps * rms_qwen) * rms_qwen
                        _, h_cur = fwd.encode_sender_from_embeddings(cur_n)
                        nxt, _ = pair.fwd(cur_n, h_cur, stride=1)
                        cur = rms_normalize(nxt) * rms_phi
                    else:
                        eps = mx.random.normal(cur.shape) * sigma
                        cur_n = rms_normalize(cur + eps * rms_phi) * rms_phi
                        _, h_cur = rev.encode_sender_from_embeddings(cur_n)
                        nxt, _ = pair.rev(cur_n, h_cur, stride=1)
                        cur = rms_normalize(nxt) * rms_qwen
                    h_hops.append(mx.stop_gradient(h_cur))
                    noises.append(eps)
                mx.eval(e_p0_n, h_p0, q0_ref, *h_hops, *noises)

                loss, grads = val_and_grad_p(pair, e_p0_n, h_p0, q0_ref, h_hops, noises)

            mx.eval(loss, grads)
            step_l += float(loss.item()) / args.grad_accum
            g_fwd, g_rev = grads["fwd"], grads["rev"]
            accum_fwd = g_fwd if accum_fwd is None else tree_map(lambda a, b: a + b, accum_fwd, g_fwd)
            accum_rev = g_rev if accum_rev is None else tree_map(lambda a, b: a + b, accum_rev, g_rev)

        inv_a = 1.0 / float(args.grad_accum)
        accum_fwd = tree_map(lambda g: g * inv_a, accum_fwd)
        accum_rev = tree_map(lambda g: g * inv_a, accum_rev)
        clip_fwd, nf = optim.clip_grad_norm(accum_fwd, max_norm=1.0)
        clip_rev, nr = optim.clip_grad_norm(accum_rev, max_norm=1.0)
        opt_fwd.update(fwd.bridge, clip_fwd)
        opt_rev.update(rev.bridge, clip_rev)
        mx.eval(fwd.bridge.parameters(), rev.bridge.parameters(), opt_fwd.state, opt_rev.state, nf, nr)

        run_loss += step_l
        if step % 25 == 0 or step == 1:
            avg_l = run_loss / (25 if step >= 25 else 1)
            elapsed = time.perf_counter() - train_t0
            eta = (elapsed / step) * (args.steps - step) / 60.0
            print(
                f"Step {step:3d}/{args.steps} | cycle_loss={avg_l:.4f} | "
                f"‖g_fwd‖={float(nf.item()):.2f} ‖g_rev‖={float(nr.item()):.2f} | "
                f"{time.perf_counter() - st:.2f}s/step | ETA {eta:.1f}m",
                flush=True,
            )
            if step >= 25:
                run_loss = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            print(f"\n--- Eval at Step {step} ---")
            m = quick_10hop_probe(fwd, rev)
            score = m["voy_s1_h10_rl"] + m["oak_s1_h10_rl"] + m["voy_s2_h10_rl"] + 0.5 * m["voy_s1_h0_rl"]
            if score > best_score:
                best_score = score
                save_updated_bridge(FWD_SRC, FWD_OUT, fwd)
                save_updated_bridge(REV_SRC, REV_OUT, rev)
                print(f"  ✓ Saved new best cycle-consistent bridges to {FWD_OUT} & {REV_OUT} (score={score:.3f})\n", flush=True)

    print(f"\nCycle-consistency training complete in {(time.perf_counter() - train_t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
