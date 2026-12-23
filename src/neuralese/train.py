"""Path A+ Phase 2B MLX Training Loop.

Trains `StridedRosettaBridge` + lightweight Receiver Reading LoRA across:
- Full multi-stride Matryoshka spectrum (`strides = 1, 2, 4, 8, 16`)
- Quantization-Aware wire noise (`FP16`, `INT8`, `INT4` straight-through)
- Multi-Mind Latent Fusion (`superpose α+β` and `delta β−α`) on real split-SQuAD
  passages + synthetic witness/contract contradiction pairs
- Multi-Layer Internal Feature Distillation (Phi-4 layers 8, 16, 24, 32) + Logit KL + CE
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from .bridge import delta, rms_normalize, superpose
from .data import (
    OAKRIDGE_PASSAGE,
    OAKRIDGE_QUESTION,
    VOYAGER_PASSAGE,
    WITNESS_A,
    WITNESS_B,
    NeuraleseSample,
    build_chat_parts,
    build_fusion_samples,
    contains_answer,
    format_sender_input,
    load_squad_mixture,
    rouge_l_f1,
    token_f1,
)
from .models import DEFAULT_RECEIVER_ID, DEFAULT_SENDER_ID, DualModelConfig, NeuraleseSystem


def prepare_tensors(
    system: NeuraleseSystem,
    sample: NeuraleseSample,
) -> tuple[mx.array, mx.array | None, mx.array, mx.array, mx.array, mx.array]:
    s_ids = mx.array(
        [system.sender_tokenizer.encode(format_sender_input(sample.passage), add_special_tokens=False)],
        dtype=mx.int32,
    )
    s_ids_b = (
        mx.array(
            [system.sender_tokenizer.encode(format_sender_input(sample.passage_b), add_special_tokens=False)],
            dtype=mx.int32,
        )
        if sample.passage_b
        else None
    )
    teacher_passage = f"{sample.passage}\n{sample.passage_b}" if sample.passage_b else sample.passage
    eng_recv_ids = mx.array(
        [system.receiver_tokenizer.encode(teacher_passage, add_special_tokens=False)],
        dtype=mx.int32,
    )
    prefix_list, suffix_list, stop_id = build_chat_parts(system.receiver_tokenizer, sample.prompt)
    target_list = system.receiver_tokenizer.encode(sample.target, add_special_tokens=False) + [stop_id]
    prefix_ids = mx.array([prefix_list], dtype=mx.int32)
    suffix_ids = mx.array([suffix_list], dtype=mx.int32)
    target_ids = mx.array([target_list], dtype=mx.int32)
    return s_ids, s_ids_b, eng_recv_ids, prefix_ids, suffix_ids, target_ids


def encode_sample_wire(
    model: NeuraleseSystem,
    sample: NeuraleseSample,
    s_ids: mx.array,
    s_ids_b: mx.array | None,
    stride: int,
    qbits: int | None,
) -> mx.array:
    """Encode either a single passage at `stride` or a fused Mind A + Mind B pair."""
    if sample.passage_b and s_ids_b is not None:
        wire_a, _ = model.encode_packet(s_ids, k=sample.blend_k, quant_bits=qbits)
        wire_b, _ = model.encode_packet(s_ids_b, k=sample.blend_k, quant_bits=qbits)
        if sample.task == "blend_delta":
            return rms_normalize(delta(wire_a, wire_b)) * model.bridge.receiver_embed_rms
        return superpose(wire_a, wire_b)
    wire, _ = model.encode_packet(s_ids, stride=stride, quant_bits=qbits)
    return wire


def evaluate(
    system: NeuraleseSystem,
    val_qa: list[NeuraleseSample],
    val_recon: list[NeuraleseSample],
    val_fusion: list[NeuraleseSample] | None = None,
    eval_stride: int = 4,
    quant_bits: int | None = None,
    max_qa_eval: int = 25,
    max_recon_eval: int = 6,
    run_litmus: bool = True,
) -> dict[str, float]:
    """Evaluate held-out blind Q&A, reconstruction ROUGE-L, fusion F1, and litmus tests."""
    qa_f1s: list[float] = []
    qa_hits: list[float] = []
    qa_losses: list[float] = []

    for sample in val_qa[:max_qa_eval]:
        s_ids, _, _, prefix_ids, suffix_ids, target_ids = prepare_tensors(system, sample)
        _, soft = system.encode_packet(s_ids, stride=eval_stride, quant_bits=quant_bits)
        loss = system.receiver_loss(soft, suffix_ids, target_ids, prefix_ids=prefix_ids)
        mx.eval(loss)
        qa_losses.append(float(loss.item()))

        pred = system.generate_from_soft_tokens(
            soft,
            prompt_text=sample.prompt,
            max_tokens=32,
            temperature=0.0,
            use_chat_template=True,
        ).strip()
        qa_f1s.append(token_f1(pred, sample.target))
        qa_hits.append(contains_answer(pred, sample.target))

    recon_rouges: list[float] = []
    recon_losses: list[float] = []
    for sample in val_recon[:max_recon_eval]:
        s_ids, _, _, prefix_ids, suffix_ids, target_ids = prepare_tensors(system, sample)
        _, soft = system.encode_packet(s_ids, stride=eval_stride, quant_bits=quant_bits)
        loss = system.receiver_loss(soft, suffix_ids, target_ids, prefix_ids=prefix_ids)
        mx.eval(loss)
        recon_losses.append(float(loss.item()))

        pred = system.generate_from_soft_tokens(
            soft,
            prompt_text=sample.prompt,
            max_tokens=110,
            temperature=0.0,
            use_chat_template=True,
        ).strip()
        recon_rouges.append(rouge_l_f1(pred, sample.target))

    fusion_f1s: list[float] = []
    if val_fusion:
        for sample in val_fusion[:12]:
            s_ids, s_ids_b, _, _, _, _ = prepare_tensors(system, sample)
            fused = encode_sample_wire(system, sample, s_ids, s_ids_b, stride=eval_stride, qbits=quant_bits)
            pred = system.generate_from_soft_tokens(
                fused,
                prompt_text=sample.prompt,
                max_tokens=56,
                temperature=0.0,
                use_chat_template=True,
            ).strip()
            fusion_f1s.append(token_f1(pred, sample.target))

    metrics = {
        "eval_stride": float(eval_stride),
        "quant_bits": float(quant_bits or 16),
        "val_qa_loss": sum(qa_losses) / max(1, len(qa_losses)),
        "val_qa_f1": sum(qa_f1s) / max(1, len(qa_f1s)),
        "val_qa_contains": sum(qa_hits) / max(1, len(qa_hits)),
        "val_recon_loss": sum(recon_losses) / max(1, len(recon_losses)),
        "val_recon_rouge_l": sum(recon_rouges) / max(1, len(recon_rouges)),
        "val_fusion_f1": sum(fusion_f1s) / max(1, len(fusion_f1s)) if fusion_f1s else 0.0,
    }

    if run_litmus:
        oak_ids = mx.array(
            [system.sender_tokenizer.encode(format_sender_input(OAKRIDGE_PASSAGE), add_special_tokens=False)],
            dtype=mx.int32,
        )
        print("  [Litmus · Oakridge Prep (0 English passage tokens to Phi-4)]")
        for s_lit in (1, 2, 4, 8):
            wire_oak, soft_oak = system.encode_packet(oak_ids, stride=s_lit, quant_bits=None)
            oak_ans = system.generate_from_soft_tokens(
                soft_oak,
                prompt_text=f"Answer concisely based on the memory above.\nQuestion: {OAKRIDGE_QUESTION}",
                max_tokens=48,
                temperature=0.0,
                use_chat_template=True,
            ).strip()
            print(f"    stride={s_lit} ({wire_oak.shape[1]:2d} vecs): {oak_ans!r}")

        voy_ids = mx.array(
            [system.sender_tokenizer.encode(format_sender_input(VOYAGER_PASSAGE), add_special_tokens=False)],
            dtype=mx.int32,
        )
        print("  [Litmus · Voyager 1 Platonic Compression Dial]")
        for s_dial in (2, 4, 8, 16):
            wire_v, voy_soft = system.encode_packet(voy_ids, stride=s_dial, quant_bits=None)
            voy_out = system.generate_from_soft_tokens(
                voy_soft,
                prompt_text="Reconstruct the passage stored in memory above accurately.",
                max_tokens=84,
                temperature=0.0,
                use_chat_template=True,
            ).strip()
            rl = rouge_l_f1(voy_out, VOYAGER_PASSAGE)
            print(f"    stride={s_dial:2d} ({wire_v.shape[1]:2d} vecs, ROUGE-L={rl:.2f}): {voy_out[:140]!r}")

        # Live Witness Fusion (α + β) Contradiction Litmus!
        wa_ids = mx.array([system.sender_tokenizer.encode(format_sender_input(WITNESS_A), add_special_tokens=False)], dtype=mx.int32)
        wb_ids = mx.array([system.sender_tokenizer.encode(format_sender_input(WITNESS_B), add_special_tokens=False)], dtype=mx.int32)
        wire_a, _ = system.encode_packet(wa_ids, k=24, quant_bits=None)
        wire_b, _ = system.encode_packet(wb_ids, k=24, quant_bits=None)
        fused_ab = superpose(wire_a, wire_b)
        contra_out = system.generate_from_soft_tokens(
            fused_ab,
            prompt_text="Answer concisely based on the memory above.\nQuestion: Identify any contradiction or impossibility between the two accounts.",
            max_tokens=64,
            temperature=0.0,
            use_chat_template=True,
        ).strip()
        print(f"  [Litmus · Witness Fusion α+β (24 fused vecs, 0 text concat)]")
        print(f"    -> {contra_out!r}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Path A+ Phase 2B Full Multi-Stride + Fusion Trainer")
    parser.add_argument("--sender-id", type=str, default=DEFAULT_SENDER_ID)
    parser.add_argument("--receiver-id", type=str, default=DEFAULT_RECEIVER_ID)
    parser.add_argument("--strides", type=str, default="1,2,4,8,16", help="Comma-separated training strides")
    parser.add_argument("--steps", type=int, default=1100, help="Optimizer update steps (~45m at 1100 steps)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Micro-steps per optimizer step")
    parser.add_argument("--lr", type=float, default=1.0e-4, help="Peak learning rate")
    parser.add_argument("--warmup", type=int, default=40, help="Warmup optimizer steps")
    parser.add_argument("--n-train-qa", type=int, default=3500)
    parser.add_argument("--n-train-recon", type=int, default=4500)
    parser.add_argument("--n-fusion-split", type=int, default=1200)
    parser.add_argument("--n-fusion-synth", type=int, default=800)
    parser.add_argument("--max-passage-tokens", type=int, default=128)
    parser.add_argument("--receiver-lora-layers", type=int, default=32)
    parser.add_argument("--receiver-lora-rank", type=int, default=16)
    parser.add_argument("--quant-prob", type=float, default=0.35, help="Prob of INT8/INT4 fake-quant per example")
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint dir to warm-start from")
    parser.add_argument("--eval-every", type=int, default=275)
    parser.add_argument("--out-dir", type=str, default="checkpoints/phase2b_full")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    strides = [int(x.strip()) for x in args.strides.split(",") if x.strip()]
    # Emphasize 4x, 8x, 16x compression while keeping 1x and 2x sharp!
    stride_weight_map = {1: 0.08, 2: 0.20, 4: 0.30, 8: 0.26, 16: 0.16}
    stride_weights = [stride_weight_map.get(s, 0.2) for s in strides]

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    print("=" * 80)
    print(f"PATH A+ PHASE 2B · Qwen3-4B (frozen) -> StridedRosetta(s={strides}) -> Phi-4-mini")
    print(f"Steps={args.steps} × grad_accum={args.grad_accum} | quant_prob={args.quant_prob} | resume={args.resume or 'scratch'}")
    print("=" * 80)

    cfg = DualModelConfig(
        sender_id=args.sender_id,
        receiver_id=args.receiver_id,
        receiver_lora_layers=args.receiver_lora_layers,
        receiver_lora_rank=args.receiver_lora_rank,
        grad_checkpoint=True,
    )
    t0 = time.perf_counter()
    system = NeuraleseSystem.from_pretrained(cfg)
    if args.resume:
        system.load_trainable(args.resume)
        print(f"Warm-started trainable weights from {args.resume}")
    print(f"Loaded dual models + Weighted Rosetta in {time.perf_counter() - t0:.1f}s | Bridge params: {system.bridge.param_count():,}")

    base_train, val_qa, val_recon = load_squad_mixture(
        system.sender_tokenizer,
        n_train_qa=args.n_train_qa,
        n_train_recon=args.n_train_recon,
        n_val_qa=60,
        n_val_recon=20,
        max_passage_tokens=args.max_passage_tokens,
        seed=args.seed,
    )
    if args.n_fusion_split > 0 or args.n_fusion_synth > 0:
        fusion_train, val_fusion = build_fusion_samples(
            system.sender_tokenizer,
            n_split_superpose=int(args.n_fusion_split * 0.65),
            n_split_delta=int(args.n_fusion_split * 0.35),
            n_synthetic=args.n_fusion_synth,
            max_passage_tokens=args.max_passage_tokens,
            seed=args.seed,
        )
    else:
        fusion_train, val_fusion = [], []
    train_data = base_train + fusion_train
    rng.shuffle(train_data)
    print(
        f"Dataset ready: {len(train_data):,} total train "
        f"(QA={args.n_train_qa}, Recon={args.n_train_recon}, Fusion={len(fusion_train)}) | "
        f"val_qa={len(val_qa)}, val_recon={len(val_recon)}, val_fusion={len(val_fusion)}"
    )

    print("\n--- Step 0 (Warm-Start Baseline at stride=4) ---")
    base_m = evaluate(
        system, val_qa, val_recon, val_fusion=val_fusion, eval_stride=4, max_qa_eval=20, max_recon_eval=5, run_litmus=True
    )
    print(
        f"  Step 0 s=4 | qa_F1={base_m['val_qa_f1']*100:.1f}% | contains={base_m['val_qa_contains']*100:.1f}% | "
        f"ROUGE-L={base_m['val_recon_rouge_l']:.3f} | fusion_F1={base_m['val_fusion_f1']*100:.1f}%"
    )

    warmup_sched = optim.linear_schedule(1e-6, args.lr, max(1, args.warmup))
    cosine_sched = optim.cosine_decay(args.lr, max(1, args.steps - args.warmup), end=args.lr * 0.08)
    lr_sched = optim.join_schedules([warmup_sched, cosine_sched], [args.warmup])
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    def single_loss(
        model: NeuraleseSystem,
        sample: NeuraleseSample,
        tok_a: mx.array,
        hid_a: mx.array,
        tok_b: mx.array | None,
        hid_b: mx.array | None,
        eng_recv_ids: mx.array,
        prefix_ids: mx.array,
        suffix_ids: mx.array,
        target_ids: mx.array,
        stride: int,
        qbits: int | None,
    ) -> mx.array:
        if sample.passage_b and tok_b is not None and hid_b is not None:
            wire_a, _ = model.bridge(tok_a, hid_a, k=sample.blend_k, quant_bits=qbits)
            wire_b, _ = model.bridge(tok_b, hid_b, k=sample.blend_k, quant_bits=qbits)
            if sample.task == "blend_delta":
                soft = rms_normalize(delta(wire_a, wire_b)) * model.bridge.receiver_embed_rms
            else:
                soft = superpose(wire_a, wire_b)
        else:
            soft, _ = model.bridge(tok_a, hid_a, stride=stride, quant_bits=qbits)
        return model.receiver_distill_loss(
            soft,
            eng_recv_ids,
            suffix_ids,
            target_ids,
            prefix_ids=prefix_ids,
        )

    loss_and_grad = nn.value_and_grad(system, single_loss)

    best_score = -1.0
    data_idx = 0
    running_loss = 0.0
    running_qa = 0.0
    running_rec = 0.0
    running_fus = 0.0
    n_qa = 0
    n_rec = 0
    n_fus = 0
    train_start = time.perf_counter()

    print(f"\n--- Starting Phase 2B Training: {args.steps} steps (grad_accum={args.grad_accum}) ---")
    for step in range(1, args.steps + 1):
        step_t0 = time.perf_counter()
        accum_grads = None
        step_loss_val = 0.0

        for _ in range(args.grad_accum):
            if data_idx >= len(train_data):
                rng.shuffle(train_data)
                data_idx = 0
            sample = train_data[data_idx]
            data_idx += 1

            s_cur = rng.choices(strides, weights=stride_weights, k=1)[0]
            qbits = None
            if args.quant_prob > 0.0 and rng.random() < args.quant_prob:
                qbits = 4 if rng.random() < 0.45 else 8

            s_ids, s_ids_b, eng_recv_ids, prefix_ids, suffix_ids, target_ids = prepare_tensors(system, sample)
            # Run 100% frozen Qwen3-4B outside the VJP tape (faster + immune to short-seq SDPA VJP!).
            tok_a, hid_a = system.encode_sender_states(s_ids)
            if s_ids_b is not None:
                tok_b, hid_b = system.encode_sender_states(s_ids_b)
                mx.eval(tok_a, hid_a, tok_b, hid_b)
            else:
                tok_b, hid_b = None, None
                mx.eval(tok_a, hid_a)

            loss, grads = loss_and_grad(
                system, sample, tok_a, hid_a, tok_b, hid_b, eng_recv_ids, prefix_ids, suffix_ids, target_ids, s_cur, qbits
            )
            mx.eval(loss, grads)

            l_val = float(loss.item())
            step_loss_val += l_val / args.grad_accum
            if sample.task == "qa":
                running_qa += l_val
                n_qa += 1
            elif sample.task == "recon":
                running_rec += l_val
                n_rec += 1
            else:
                running_fus += l_val
                n_fus += 1

            accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)

        inv_accum = 1.0 / float(args.grad_accum)
        accum_grads = tree_map(lambda g: g * inv_accum, accum_grads)
        clipped_grads, grad_norm = optim.clip_grad_norm(accum_grads, max_norm=1.0)
        optimizer.update(system, clipped_grads)
        mx.eval(system.parameters(), optimizer.state, grad_norm)

        running_loss += step_loss_val
        step_dt = time.perf_counter() - step_t0

        if step % 25 == 0 or step == 1:
            avg_loss = running_loss / (25 if step >= 25 else 1)
            avg_qa = running_qa / max(1, n_qa)
            avg_rec = running_rec / max(1, n_rec)
            avg_fus = running_fus / max(1, n_fus)
            elapsed = time.perf_counter() - train_start
            eta_min = (elapsed / step) * (args.steps - step) / 60.0
            cur_lr = float(optimizer.learning_rate.item()) if hasattr(optimizer.learning_rate, "item") else float(optimizer.learning_rate)
            print(
                f"Step {step:4d}/{args.steps} | loss={avg_loss:.3f} (qa={avg_qa:.2f}, rec={avg_rec:.2f}, fus={avg_fus:.2f}) | "
                f"‖g‖={float(grad_norm.item()):.2f} | lr={cur_lr:.2e} | {step_dt:.2f}s/step | ETA {eta_min:.1f}m",
                flush=True,
            )
            running_loss = 0.0
            running_qa = 0.0
            running_rec = 0.0
            running_fus = 0.0
            n_qa = 0
            n_rec = 0
            n_fus = 0

        if step % args.eval_every == 0 or step == args.steps:
            print(f"\n--- Eval at Step {step} ---")
            m = evaluate(
                system,
                val_qa,
                val_recon,
                val_fusion=val_fusion,
                eval_stride=4,
                max_qa_eval=25 if step == args.steps else 20,
                max_recon_eval=8 if step == args.steps else 4,
                run_litmus=True,
            )
            m["step"] = float(step)
            m["elapsed_s"] = time.perf_counter() - train_start
            print(
                f"  Eval s=4 | qa_loss={m['val_qa_loss']:.3f} | qa_F1={m['val_qa_f1']*100:.1f}% | "
                f"contains={m['val_qa_contains']*100:.1f}% | ROUGE-L={m['val_recon_rouge_l']:.3f} | "
                f"fusion_F1={m['val_fusion_f1']*100:.1f}%\n",
                flush=True,
            )
            with metrics_path.open("a") as f:
                f.write(json.dumps(m) + "\n")

            score = m["val_qa_f1"] + m["val_recon_rouge_l"] + m["val_fusion_f1"]
            if score > best_score:
                best_score = score
                system.save_trainable(out_dir / "best")
                print(f"  ✓ Saved new best checkpoint to {out_dir / 'best'} (s=4 F1={m['val_qa_f1']*100:.1f}%, fus={m['val_fusion_f1']*100:.1f}%)")

    system.save_trainable(out_dir / "final")

    print("\n" + "=" * 80)
    print("FINAL PHASE 2B RATE-DISTORTION & QUANTIZATION SWEEP (Held-Out Validation)")
    print("=" * 80)
    rd_results = []
    for s_eval, qb in [(1, None), (2, None), (2, 4), (4, None), (4, 4), (8, None), (16, None)]:
        rm = evaluate(
            system,
            val_qa,
            val_recon,
            val_fusion=val_fusion if (s_eval == 4 and qb is None) else None,
            eval_stride=s_eval,
            quant_bits=qb,
            max_qa_eval=25,
            max_recon_eval=6,
            run_litmus=False,
        )
        rd_results.append(rm)
        q_lbl = f"INT{qb}" if qb else "FP16"
        fus_str = f" | Fusion F1={rm['val_fusion_f1']*100:5.1f}%" if rm["val_fusion_f1"] > 0 else ""
        print(
            f"  stride={s_eval:2d} {q_lbl} ({s_eval:2d}x) | "
            f"Blind Q&A F1={rm['val_qa_f1']*100:5.1f}% | "
            f"Contains={rm['val_qa_contains']*100:5.1f}% | "
            f"Recon ROUGE-L={rm['val_recon_rouge_l']:.3f}{fus_str}"
        )
    (out_dir / "rate_distortion.json").write_text(json.dumps(rd_results, indent=2))
    print(f"\nPhase 2B complete in {(time.perf_counter() - train_start)/60:.1f} min. Saved to {out_dir}.")


if __name__ == "__main__":
    main()
