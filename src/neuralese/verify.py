"""Phase 0 Verification: Zero-token model load, gradient flow, and throughput check."""

from __future__ import annotations

import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from .bridge import delta, slerp, steer, superpose
from .models import DEFAULT_RECEIVER_ID, DEFAULT_SENDER_ID, DualModelConfig, NeuraleseSystem


def main() -> None:
    print("=" * 72)
    print("NEURALESE PHASE 0 VERIFICATION (Qwen3-4B -> Phi-4-mini, zero HF token)")
    print("=" * 72)
    print(f"Device: {mx.default_device()}")
    print(f"Sender:   {DEFAULT_SENDER_ID}")
    print(f"Receiver: {DEFAULT_RECEIVER_ID}")

    t0 = time.perf_counter()
    cfg = DualModelConfig(receiver_lora_layers=0, grad_checkpoint=True)
    system = NeuraleseSystem.from_pretrained(cfg)
    load_s = time.perf_counter() - t0
    print(f"\n[1/4] Loaded both models + Rosetta Stone anchor in {load_s:.1f}s")
    print(f"  Sender hidden_size:   {system.d_sender}  ({len(system.sender.layers)} layers)")
    print(f"  Receiver hidden_size: {system.d_receiver}  ({len(system.receiver.layers)} layers)")
    print(f"  Bridge params:        {system.bridge.param_count():,}")

    trainable = tree_flatten(system.trainable_parameters())
    receiver_trainable = [k for k, _ in trainable if k.startswith("receiver.")]
    sender_trainable = [k for k, _ in trainable if k.startswith("sender.")]
    bridge_trainable = [k for k, _ in trainable if k.startswith("bridge.")]
    total_trainable_params = sum(v.size for _, v in trainable)
    print(
        f"  Trainable params:     {total_trainable_params:,} "
        f"(bridge={len(bridge_trainable)} tensors, sender={len(sender_trainable)} tensors, receiver={len(receiver_trainable)} tensors)"
    )
    assert len(receiver_trainable) == 0 and len(sender_trainable) == 0, "Both base LLMs MUST remain strictly frozen!"

    # Prepare a realistic test passage + blind question + target answer
    passage = (
        "Oakridge Prep has two seats remaining for the Fall 2027 cohort. "
        "Base tuition is $14,800 per year, with a 16% sibling discount bringing "
        "net tuition to $12,432. Tours are available Tuesday at 2:00 PM."
    )
    question = "Question: What is the net tuition after the sibling discount?\nAnswer:"
    target = " $12,432 per year."

    s_ids = mx.array([system.sender_tokenizer.encode(passage)], dtype=mx.int32)
    p_ids = mx.array([system.receiver_tokenizer.encode(question)], dtype=mx.int32)
    t_ids = mx.array([system.receiver_tokenizer.encode(target, add_special_tokens=False)], dtype=mx.int32)

    print(f"\n[2/4] Testing Matryoshka forward + backward gradient flow (k=8, INT4 fake-quant)...")

    def loss_fn(model: NeuraleseSystem, stride: int = 2, qbits: int | None = 4) -> mx.array:
        _, soft = model.encode_packet(s_ids, stride=stride, quant_bits=qbits)
        return model.receiver_loss(soft, p_ids, t_ids)

    loss_and_grad = nn.value_and_grad(system, loss_fn)
    optimizer = optim.AdamW(learning_rate=1e-4)

    # Warmup + steady-state steps across stride=2 (INT4) and stride=4 (INT4)
    for step, s_test in enumerate((2, 2, 4)):
        ts = time.perf_counter()
        loss, grads = loss_and_grad(system, s_test, 4)
        optimizer.update(system, grads)
        mx.eval(loss, system.parameters(), optimizer.state)
        dt = time.perf_counter() - ts
        grad_flat = dict(tree_flatten(grads))
        pack_gnorm = float(mx.sqrt(mx.sum(grad_flat["bridge.pack_in.weight"] ** 2)).item())
        sal_gnorm = float(mx.sqrt(mx.sum(grad_flat["bridge.sal_w1.weight"] ** 2)).item())
        ref_gnorm = float(mx.sqrt(mx.sum(grad_flat["bridge.ref_down.weight"] ** 2)).item())
        print(
            f"  Step {step + 1} (stride={s_test}): loss={float(loss.item()):.4f} | dt={dt:.2f}s | "
            f"‖∇pack_in‖={pack_gnorm:.3e} | ‖∇salience‖={sal_gnorm:.3e} | ‖∇refiner‖={ref_gnorm:.3e}"
        )
        assert pack_gnorm > 0.0 and sal_gnorm > 0.0 and ref_gnorm > 0.0, "Zero gradients on bridge!"

    print("\n[3/4] Testing latent algebra + ZERO-SHOT Centered Glass-Box Wiretap...")
    passage_b = "North Bay Bridge dashcam logged the red sedan crossing lane 3 at 9:18 PM."
    s_ids_b = mx.array([system.sender_tokenizer.encode(passage_b)], dtype=mx.int32)
    wire_a, _ = system.encode_packet(s_ids, k=8, quant_bits=None)
    wire_b, _ = system.encode_packet(s_ids_b, k=8, quant_bits=None)
    w_sup = superpose(wire_a, wire_b)
    w_mid = slerp(wire_a, wire_b, 0.5)
    w_del = delta(wire_a, wire_b)
    w_str = steer(wire_a, w_del, 0.25)
    mx.eval(w_sup, w_mid, w_del, w_str)
    print(f"  Wire shape: {wire_a.shape} | INT4 payload: {system.bridge.payload_bytes(int(wire_a.shape[1]), 4):,} bytes")
    print(f"  All algebra ops finite: {bool(mx.all(mx.isfinite(w_sup)) and mx.all(mx.isfinite(w_mid)) and mx.all(mx.isfinite(w_del)) and mx.all(mx.isfinite(w_str)))}")
    wiretap = system.wiretap_topk(wire_a, top_k=4)
    for idx, top in enumerate(wiretap[:4]):
        pretty = ", ".join(f"{tok!r}:{sc:.2f}" for tok, sc in top)
        print(f"  Wiretap p{idx+1}: {pretty}")

    print("\n[4/4] Testing KV-cached generation from Rosetta-Anchored Neuralese...")
    t_gen = time.perf_counter()
    sample_out = system.generate_from_soft_tokens(wire_a, question, max_tokens=24, temperature=0.0)
    gen_s = time.perf_counter() - t_gen
    mem_gb = mx.get_active_memory() / (1024 ** 3)
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    print(f"  Untrained receiver output ({gen_s:.2f}s): {sample_out!r}")
    print(f"  Active Metal memory: {mem_gb:.2f} GB | Peak: {peak_gb:.2f} GB")
    print("\nPHASE 0 PASSED! Ready for Phase 1 smoke-test training.")


if __name__ == "__main__":
    main()
