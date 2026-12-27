"""Stage 2 (Single-Heavy-Model Subprocess): Joint End-to-End Hybrid Training.

Resident weights (~8.6 GB total, strictly ONE 4B model loaded!):
- `Phi-4-mini-instruct` (bf16 ~7.6 GB, reader LoRA r=16 on all 32L)
- Detached `Qwen3` top-4 layers `layers[32:36]` + norm (~0.81 GB, LoRA r=16 q/k/v/o)
- `MatryoshkaQFormer` (2L, d_q=1024, k in {8, 16})
- `GlassBoxWiretapHead` (<0.1 ms, 4 orthogonal governance flags)

Modes:
- `--smoke`: Mandatory 10-step TRAIN-ONLY memory smoke (asserts all rows split=='train').
  Reads `tmp_smoke_cache/`, logs `ru_maxrss` and `mx.get_peak_memory()` every step.
- `--full`: 600-step resumable training (`<= 13 min` / `780s` per lock hold), reading
  `state_cache/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load as mlx_load

from common import (
    FLAG_NAMES,
    HERE,
    PHI_ID,
    ROSETTA_CACHE,
    assert_train_only,
    build_phi_chat_parts,
    build_question_prompt,
    check_mem,
    get_rss_gb,
    gpu_lock,
    load_handoff_mt,
    load_real_qa,
    set_mlx_limits,
)
from model_hybrid import HybridReaderSystem, load_qwen_top4, param_count


def load_h32(h32_dir: Path, item_id: str) -> mx.array:
    arr = np.load(str(h32_dir / f"{item_id}.npy"))
    return mx.array(arr[None, :, :], dtype=mx.bfloat16)


def make_train_tensors(tok, row: dict, drop_entities: bool = False) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
    prompt = build_question_prompt(row["question"], entities_str=None if drop_entities else row["entities_str"])
    p_ids, s_ids, stop_id = build_phi_chat_parts(tok, prompt)
    ans = row["golds"][0].strip()
    t_ids = tok.encode(ans, add_special_tokens=False) + [stop_id]
    prefix_mx = mx.array([p_ids], dtype=mx.int32)
    suffix_mx = mx.array([s_ids], dtype=mx.int32)
    target_mx = mx.array([t_ids], dtype=mx.int32)
    if row["task"] == "handoff_mt":
        flags = mx.array([[float(row[f]) for f in FLAG_NAMES]], dtype=mx.float32)
    else:
        flags = None
    return prefix_mx, suffix_mx, target_mx, flags


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="10-step TRAIN-ONLY memory smoke")
    mode.add_argument("--full", action="store_true", help="Full 600-step resumable training")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--wiretap-weight", type=float, default=2.0)
    parser.add_argument("--ent-drop-prob", type=float, default=0.25, help="Drop entities_str on p of train steps to force non-entity context through k vectors")
    parser.add_argument("--qwen-lora-rank", type=int, default=16)
    parser.add_argument("--phi-lora-rank", type=int, default=16)
    parser.add_argument("--freeze-qwen-top4", action="store_true", help="Optional ablation: freeze Qwen3 top-4 LoRA")
    parser.add_argument("--max-chunk-seconds", type=int, default=780)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--warm-start", type=str, default="", help="Optional Stage 2a warm_qformer_wiretap.safetensors path")
    parser.add_argument("--out-subdir", type=str, default="")
    args = parser.parse_args()

    set_mlx_limits(mx)
    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    if args.smoke:
        cache_dir = HERE / "tmp_smoke_cache"
        h32_dir = cache_dir / "h32"
        out_dir = HERE / "out_smoke"
        smoke_ids = set(json.loads((cache_dir / "smoke_ids.json").read_text()))
        mt_tr = [r for r in load_handoff_mt(("train",)) if r["id"] in smoke_ids]
        rq_tr = [r for r in load_real_qa(("train",)) if r["id"] in smoke_ids]
        assert_train_only(mt_tr)
        assert_train_only(rq_tr)
        total_steps = 10
        grad_accum = 4  # fast 10-step memory stress check with full backward + AdamW
        label = "stage2_smoke"
    else:
        cache_dir = HERE / "state_cache"
        h32_dir = cache_dir / "h32"
        sub = args.out_subdir or ("ckpt_full_qwen_frozen" if args.freeze_qwen_top4 else "ckpt_full")
        out_dir = HERE / sub
        mt_tr = load_handoff_mt(("train",))
        rq_tr = load_real_qa(("train",))
        assert_train_only(mt_tr)
        assert_train_only(rq_tr)
        total_steps = args.steps
        grad_accum = args.grad_accum
        label = "stage2_full"

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"
    state_path = out_dir / "state.json"

    # Load target receiver RMS from cached Rosetta matrix if available.
    receiver_rms = 0.176
    if ROSETTA_CACHE.exists():
        receiver_rms = float(np.load(str(ROSETTA_CACHE))["receiver_rms"])
    norm_stats_path = (HERE / "state_cache" / "qwen_norm_stats.npz")
    assert norm_stats_path.exists(), f"Missing train-only z-norm stats: {norm_stats_path}"
    ns = np.load(str(norm_stats_path))
    src_mu = mx.array(ns["mu"].astype(np.float32))
    src_std = mx.array(ns["std"].astype(np.float32))

    print(f"[{label}] Train pool: handoff_mt={len(mt_tr)}, real_qa={len(rq_tr)}, receiver_rms={receiver_rms:.4f}")
    print(f"[{label}] steps={total_steps}, grad_accum={grad_accum}, qwen_lora={'OFF' if args.freeze_qwen_top4 else args.qwen_lora_rank}, phi_lora={args.phi_lora_rank}")

    with gpu_lock(label) as lock_info:
        t_hold0 = lock_info["hold_start"]
        t0 = time.perf_counter()
        phi, p_tok = mlx_load(PHI_ID)
        qwen_top4 = load_qwen_top4(
            cache_dir,
            lora_rank=0 if args.freeze_qwen_top4 else args.qwen_lora_rank,
            lora_scale=2.0,
        )
        system = HybridReaderSystem(
            phi_model=phi,
            qwen_top4=qwen_top4,
            receiver_rms=receiver_rms,
            d_q=1024,
            n_heads=8,
            qformer_layers=2,
            phi_lora_rank=args.phi_lora_rank,
            phi_lora_scale=1.0,
        )
        system.qformer.set_norm_stats(src_mu, src_std)
        if not args.smoke and args.warm_start and not state_path.exists():
            ws_path = Path(args.warm_start)
            assert ws_path.exists(), f"Missing warm-start weights: {ws_path}"
            ws_w = mx.load(str(ws_path))
            system.update(tree_unflatten(list(ws_w.items())))
            mx.eval(system.parameters())
            print(f"[{label}] Warm-started Q-Former + Wiretap from {ws_path}", flush=True)
        print(
            f"[{label}] Built HybridReaderSystem in {time.perf_counter()-t0:.1f}s | "
            f"trainable params: total={param_count(system):,} "
            f"(qwen_top4={param_count(system.qwen_top4):,}, qformer={param_count(system.qformer):,}, "
            f"wiretap={param_count(system.wiretap):,}, phi_lora={param_count(system.phi):,})",
            flush=True,
        )
        check_mem(mx, f"{label}_after_load", log=True)

        warmup_sched = optim.linear_schedule(1e-6, args.lr, max(1, min(args.warmup, total_steps // 2)))
        cosine_sched = optim.cosine_decay(args.lr, max(1, total_steps - min(args.warmup, total_steps // 2)), end=args.lr * 0.08)
        lr_sched = optim.join_schedules([warmup_sched, cosine_sched], [min(args.warmup, total_steps // 2)])
        optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=0.05)

        start_step = 1
        mt_idx = 0
        rq_idx = 0
        if not args.smoke and state_path.exists() and (out_dir / "adapter.safetensors").exists():
            st = json.loads(state_path.read_text())
            start_step = int(st["last_step"]) + 1
            mt_idx = int(st.get("mt_idx", 0))
            rq_idx = int(st.get("rq_idx", 0))
            system.load_adapter(out_dir)
            if (out_dir / "optimizer.safetensors").exists():
                opt_w = mx.load(str(out_dir / "optimizer.safetensors"))
                optimizer.state = tree_unflatten(list(opt_w.items()))
                mx.eval(optimizer.state)
            print(f"[{label}] Resumed from step {start_step - 1}/{total_steps}", flush=True)

        # Deterministic shuffled pools (reseeded reproducibly for resume consistency)
        mt_pool = list(mt_tr)
        rq_pool = list(rq_tr)
        random.Random(args.seed + 11).shuffle(mt_pool)
        random.Random(args.seed + 17).shuffle(rq_pool)

        def _loss_fn(model, h32, p_mx, s_mx, t_mx, k_val, f_mx):
            tot, ce, wl = model.phi_loss_and_wiretap(
                h32, p_mx, s_mx, t_mx,
                k=k_val,
                flag_targets=f_mx,
                wiretap_weight=args.wiretap_weight,
                grad_checkpoint=True,
            )
            return tot, (ce, wl)

        loss_and_grad = nn.value_and_grad(system, _loss_fn)

        step = start_step - 1
        max_rss_seen = get_rss_gb()
        max_mlx_peak_seen = float(mx.get_peak_memory()) / 1e9
        hit_mem_abort = False

        for step in range(start_step, total_steps + 1):
            if not args.smoke and (time.perf_counter() - t_hold0 >= args.max_chunk_seconds):
                print(f"[{label}] Chunk budget reached at step {step-1}/{total_steps}; saving & releasing lock.", flush=True)
                step -= 1
                break

            t_s0 = time.perf_counter()
            accum_grads = None
            s_tot = 0.0
            s_ce = 0.0
            s_wl = 0.0
            n_wl = 0

            for m_i in range(grad_accum):
                # Alternate 50% handoff_mt / 50% real_qa
                use_mt = ((step * grad_accum + m_i) % 2 == 0)
                if use_mt:
                    row = mt_pool[mt_idx % len(mt_pool)]
                    mt_idx += 1
                else:
                    row = rq_pool[rq_idx % len(rq_pool)]
                    rq_idx += 1

                k_val = 8 if ((step * grad_accum + m_i) % 4 < 2) else 16
                h32 = load_h32(h32_dir, row["id"])
                drop_ent = (rng.random() < args.ent_drop_prob)
                p_mx, s_mx, t_mx, f_mx = make_train_tensors(p_tok, row, drop_entities=drop_ent)

                (loss, (ce_l, w_l)), grads = loss_and_grad(system, h32, p_mx, s_mx, t_mx, k_val, f_mx)
                mx.eval(loss, ce_l, w_l, grads)

                s_tot += float(loss.item()) / grad_accum
                s_ce += float(ce_l.item()) / grad_accum
                if f_mx is not None:
                    s_wl += float(w_l.item())
                    n_wl += 1

                accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)

            inv = 1.0 / float(grad_accum)
            accum_grads = tree_map(lambda g: g * inv, accum_grads)
            clipped, gnorm = optim.clip_grad_norm(accum_grads, max_norm=1.0)
            optimizer.update(system, clipped)
            mx.eval(system.parameters(), optimizer.state, gnorm)

            dt = time.perf_counter() - t_s0
            m_info = check_mem(mx, f"step_{step}", log=False)
            max_rss_seen = max(max_rss_seen, m_info["rss_max_gb"])
            max_mlx_peak_seen = max(max_mlx_peak_seen, m_info["peak_gb"])

            row_log = {
                "step": step,
                "loss": round(s_tot, 4),
                "ce": round(s_ce, 4),
                "wiretap_bce": round(s_wl / max(1, n_wl), 4),
                "grad_norm": round(float(gnorm.item()), 4),
                "step_s": round(dt, 3),
                **m_info,
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(row_log) + "\n")

            if args.smoke or step == 1 or step % 10 == 0 or step == total_steps:
                print(
                    f"[{label}] step {step:3d}/{total_steps} | loss={s_tot:.3f} (ce={s_ce:.3f}, wt={s_wl/max(1,n_wl):.3f}) | "
                    f"‖g‖={row_log['grad_norm']:.2f} | {dt:.2f}s | peak_mlx={m_info['peak_gb']:.2f}GB | rss={m_info['rss_max_gb']:.2f}GB",
                    flush=True,
                )

            if args.smoke and step % 2 == 0:
                mx.clear_cache()
            elif step % 25 == 0:
                mx.clear_cache()

            if m_info["rss_max_gb"] >= 19.5:
                print(f"[{label}] Approaching 20GB RSS ceiling ({m_info['rss_max_gb']:.2f}GB); saving & stopping!", flush=True)
                hit_mem_abort = True
                break

        meta = {
            "last_step": step,
            "total_steps": total_steps,
            "done": bool(step >= total_steps),
            "mt_idx": mt_idx,
            "rq_idx": rq_idx,
            "max_rss_gb": round(max_rss_seen, 3),
            "max_mlx_peak_gb": round(max_mlx_peak_seen, 3),
            "hit_mem_abort": hit_mem_abort,
            "smoke": bool(args.smoke),
            "freeze_qwen_top4": bool(args.freeze_qwen_top4),
            "qwen_lora_rank": 0 if args.freeze_qwen_top4 else args.qwen_lora_rank,
            "phi_lora_rank": args.phi_lora_rank,
            "wiretap_weight": args.wiretap_weight,
            "receiver_rms": receiver_rms,
        }
        system.save_adapter(out_dir, meta=meta)
        if not args.smoke and step < total_steps:
            opt_flat = {k: v for k, v in tree_flatten(optimizer.state) if isinstance(v, mx.array)}
            mx.save_safetensors(str(out_dir / "optimizer.safetensors"), opt_flat)
        print(f"[{label}] SAVED {out_dir} | meta={json.dumps(meta)}", flush=True)

        del system, phi, qwen_top4, optimizer
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
