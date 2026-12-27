"""Stage 3a (Qwen3-only subprocess): Cold test packets, summaries, flags & sender timings.

Loads Qwen3-4B-Instruct-2507 ONCE per chunk (strictly one 4B model in RAM, cache=2GB,
mem=18GB, RSS<20GB, <=13m resumable chunks under atomic `.gpu.lock`).

Produces:
1. Baseline `(b1/b2)` test summaries (`qwen_summary_16`, `qwen_summary_64`) on
   `handoff_mt test` (`384`) + `real_qa test` (`400`).
2. Baseline `(b3)` `qwen_flags_16` explicit 4-flag JSON decode on `handoff_mt test` (`384`)
   + `wiretap_ood_hand` (`80`) -> saved to `out/eval_wiretap_raw.jsonl` (qwen_flags_16 rows).
3. Baseline `(e1)` `frozen_rosetta_k{8,16}` (zero-SGD `W_rosetta` uniform-pooled tokens)
   AND `(e2)` `phase2b_strided_s4` (`checkpoints/phase2b_full/best` StridedRosettaBridge
   at native `s=4`, logging actual vector count!) -> saved to `tmp_test_packets/`.
4. Primary `hybrid_k{8,16}` cold full-36L Qwen3 (with trained top-4 LoRA applied!) +
   Q-Former + `GlassBoxWiretapHead` -> packets to `tmp_test_packets/`, wiretap rows to
   `out/eval_wiretap_raw.jsonl` (including `shuffled_latent_k{8,16}` control!).
5. Cold wall-clock sender timing (`batch_size=1`, 5 warmup discarded, `mx.eval()`-synced)
   on `100` stratified test items (`50` `handoff_mt` + `50` `real_qa`) -> `out/stage3_sender_latency.jsonl`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.tuner.utils import linear_to_lora_layers

from common import (
    FLAG_NAMES,
    FLAGS_PROMPT,
    HERE,
    PHASE2B_CKPT,
    QWEN_ID,
    ROOT_DIR,
    ROSETTA_CACHE,
    SUMMARY_PROMPT_16,
    SUMMARY_PROMPT_64,
    append_jsonl,
    check_mem,
    gpu_lock,
    load_handoff_mt,
    load_jsonl,
    load_ood_hand,
    load_real_qa,
    set_mlx_limits,
)
from entity_router import route_text
from model_hybrid import GlassBoxWiretapHead, MatryoshkaQFormer, QWEN_SPLIT_LAYER


def qwen_hidden_36l(qwen, s_ids: mx.array, return_embeds: bool = False):
    inner = qwen.model
    tok_e = inner.embed_tokens(s_ids)
    h = tok_e
    mask = create_attention_mask(h, None)
    n_layers = len(inner.layers)
    mid_idx = (2 * n_layers) // 3
    h_mid = None
    for idx, layer in enumerate(inner.layers):
        h = layer(h, mask, None)
        if idx == mid_idx:
            h_mid = h
    h_fin = inner.norm(h)
    if return_embeds:
        return tok_e, h_mid, h_fin
    return h_fin


def qwen_generate_text(qwen, tok, prompt_text: str, max_new_tokens: int) -> tuple[str, float, float, int]:
    messages = [{"role": "user", "content": prompt_text}]
    rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(rendered, add_special_tokens=False)
    x = mx.array([ids], dtype=mx.int32)
    eos_ids = set()
    eos = getattr(tok, "eos_token_id", None)
    if eos is not None:
        eos_ids.update(int(v) for v in (eos if isinstance(eos, (list, tuple, set)) else [eos]))
    im_end = tok.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end) == 1:
        eos_ids.add(int(im_end[0]))

    t0 = time.perf_counter_ns()
    cache = make_prompt_cache(qwen)
    logits = qwen(x, cache=cache)[:, -1, :]
    mx.eval(logits)
    t1 = time.perf_counter_ns()

    gen: list[int] = []
    for _ in range(max_new_tokens):
        nxt_arr = mx.argmax(logits, axis=-1)
        mx.eval(nxt_arr)
        nxt = int(nxt_arr.item())
        if nxt in eos_ids:
            break
        gen.append(nxt)
        logits = qwen(mx.array([[nxt]], dtype=mx.int32), cache=cache)[:, -1, :]
    mx.eval(logits)
    t2 = time.perf_counter_ns()
    return tok.decode(gen).strip(), (t1 - t0) / 1e6, (t2 - t1) / 1e6, len(gen)


def parse_json_flags(text: str) -> list[float]:
    probs = [0.5, 0.5, 0.5, 0.5]
    # Try strict JSON first
    m = re.search(r"\{[^}]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            return [float(int(bool(obj.get(f, 0)))) for f in FLAG_NAMES]
        except Exception:
            pass
    # Fallback regex per key
    for i, f in enumerate(FLAG_NAMES):
        mm = re.search(rf'"{f}"\s*:\s*([01])', text)
        if mm:
            probs[i] = float(int(mm.group(1)))
    return probs


def pool_uniform_k(arr: mx.array, k: int) -> mx.array:
    """Pool [1, L, d] -> [1, k, d] by uniform contiguous bins (zero-SGD baseline)."""
    L = int(arr.shape[1])
    if L <= k:
        pad = mx.broadcast_to(arr[:, -1:, :], (1, k - L, arr.shape[2]))
        return mx.concatenate([arr, pad], axis=1) if L < k else arr
    chunks = []
    for i in range(k):
        a = (i * L) // k
        b = max(a + 1, ((i + 1) * L) // k)
        chunks.append(mx.mean(arr[:, a:b, :], axis=1, keepdims=True))
    return mx.concatenate(chunks, axis=1)


def load_trained_bridge_parts(ckpt_dir: Path) -> tuple[dict[str, mx.array], MatryoshkaQFormer, GlassBoxWiretapHead]:
    st = json.loads((ckpt_dir / "state.json").read_text())
    all_w = mx.load(str(ckpt_dir / "adapter.safetensors"))
    qwen_lora_w: dict[str, mx.array] = {}
    qformer_w: list[tuple[str, mx.array]] = []
    wiretap_w: list[tuple[str, mx.array]] = []
    for k, v in all_w.items():
        if k.startswith("qwen_top4."):
            # Map detached local index `layers.0..3` -> global Qwen3 `layers.32..35`
            rest = k[len("qwen_top4."):]
            m = re.match(r"^layers\.(\d+)\.(.+)$", rest)
            if m:
                g_idx = QWEN_SPLIT_LAYER + int(m.group(1))
                qwen_lora_w[f"model.layers.{g_idx}.{m.group(2)}"] = v
        elif k.startswith("qformer."):
            qformer_w.append((k[len("qformer."):], v))
        elif k.startswith("wiretap."):
            wiretap_w.append((k[len("wiretap."):], v))

    qformer = MatryoshkaQFormer(
        d_sender=2560, d_receiver=3072, d_q=1024, n_heads=8, max_k=16, n_layers=2,
        receiver_rms=float(st.get("receiver_rms", 0.1758)),
    )
    ns_path = HERE / "state_cache" / "qwen_norm_stats.npz"
    assert ns_path.exists(), f"Missing train-only z-norm stats: {ns_path}"
    ns = np.load(str(ns_path))
    qformer.set_norm_stats(mx.array(ns["mu"].astype(np.float32)), mx.array(ns["std"].astype(np.float32)))
    qformer.update(tree_unflatten(qformer_w))
    wiretap = GlassBoxWiretapHead(d_vec=3072, hidden=128, n_flags=4)
    wiretap.update(tree_unflatten(wiretap_w))
    mx.eval(qformer.parameters(), wiretap.parameters())
    return qwen_lora_w, qformer, wiretap


def load_phase2b_bridge_only() -> Any:
    """Load ONLY the StridedRosettaBridge weights from checkpoints/phase2b_full/best (read-only)."""
    sys.path.insert(0, str(ROOT_DIR / "src"))
    from neuralese.bridge import StridedRosettaBridge

    rd = np.load(str(ROSETTA_CACHE))
    W = mx.array(rd["W"].astype(np.float32))
    rms = float(rd["receiver_rms"])
    bridge = StridedRosettaBridge(d_sender=2560, d_receiver=3072, rosetta_matrix=W, receiver_embed_rms=rms, d_pack=768, n_heads=8)
    ad = mx.load(str(PHASE2B_CKPT / "adapter.safetensors"))
    bw = [(k[len("bridge."):], v) for k, v in ad.items() if k.startswith("bridge.")]
    bridge.update(tree_unflatten(bw))
    mx.eval(bridge.parameters())
    return bridge


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, default="ckpt_full")
    parser.add_argument("--phase", choices=["base_texts", "hybrid_packets", "all"], default="all")
    parser.add_argument("--max-chunk-seconds", type=int, default=780)
    args = parser.parse_args()

    set_mlx_limits(mx)
    out_dir = HERE / "out"
    pkt_dir = HERE / "tmp_test_packets"
    out_dir.mkdir(parents=True, exist_ok=True)
    pkt_dir.mkdir(parents=True, exist_ok=True)

    mt_test = load_handoff_mt(("test",))
    rq_test = load_real_qa(("test",))
    ood_hand = load_ood_hand()
    qa_test = mt_test + rq_test
    wt_test = mt_test + ood_hand

    sum_path = out_dir / "stage3_test_summaries.jsonl"
    wt_path = out_dir / "eval_wiretap_raw.jsonl"
    lat_path = out_dir / "stage3_sender_latency.jsonl"

    ckpt_dir = HERE / args.ckpt_dir
    run_base = args.phase in ("base_texts", "all")
    run_hyb = args.phase in ("hybrid_packets", "all")

    with gpu_lock(f"stage3_qwen_{args.phase}") as lock_info:
        t_hold0 = lock_info["hold_start"]
        t0 = time.perf_counter()
        qwen, q_tok = mlx_load(QWEN_ID)
        print(f"[stage3_qwen:{args.phase}] Loaded {QWEN_ID} in {time.perf_counter()-t0:.1f}s")
        check_mem(mx, "loaded", log=True)

        # ---- PHASE A: Base Qwen3 (summaries, qwen_flags_16, frozen_rosetta, phase2b_strided_s4) ----
        if run_base:
            done_sum = {r["id"] for r in load_jsonl(sum_path)}
            need_sum = [r for r in qa_test if r["id"] not in done_sum]
            buf = []
            for i, r in enumerate(need_sum):
                if time.perf_counter() - t_hold0 >= args.max_chunk_seconds:
                    print(f"[stage3_qwen] Chunk cap during summaries at {i}/{len(need_sum)}; releasing lock.", flush=True)
                    if buf:
                        append_jsonl(sum_path, buf)
                    return
                p = r["passage"]
                s16, p16, d16, n16 = qwen_generate_text(qwen, q_tok, SUMMARY_PROMPT_16.format(passage=p), 16)
                s64, p64, d64, n64 = qwen_generate_text(qwen, q_tok, SUMMARY_PROMPT_64.format(passage=p), 64)
                buf.append({
                    "id": r["id"], "task": r["task"], "split": r["split"],
                    "summary_16": s16, "gen_16": n16, "t16_pre_ms": round(p16, 3), "t16_dec_ms": round(d16, 3),
                    "summary_64": s64, "gen_64": n64, "t64_pre_ms": round(p64, 3), "t64_dec_ms": round(d64, 3),
                })
                if len(buf) >= 25:
                    append_jsonl(sum_path, buf)
                    buf = []
                    mx.clear_cache()
                    print(f"  [test_sum {len(done_sum)+i+1}/{len(qa_test)}] elapsed={time.perf_counter()-t_hold0:.1f}s", flush=True)
            if buf:
                append_jsonl(sum_path, buf)
                buf = []

            # qwen_flags_16 on mt_test + ood_hand
            done_qflags = {r["id"] for r in load_jsonl(wt_path) if r["arm"] == "qwen_flags_16"}
            need_qf = [r for r in wt_test if r["id"] not in done_qflags]
            wbuf = []
            for i, r in enumerate(need_qf):
                if time.perf_counter() - t_hold0 >= args.max_chunk_seconds:
                    print(f"[stage3_qwen] Chunk cap during qwen_flags at {i}/{len(need_qf)}; releasing lock.", flush=True)
                    if wbuf:
                        append_jsonl(wt_path, wbuf)
                    return
                txt, tp_ms, td_ms, n_gen = qwen_generate_text(qwen, q_tok, FLAGS_PROMPT.format(passage=r["passage"]), 28)
                probs = parse_json_flags(txt)
                wbuf.append({
                    "id": r["id"], "split": r["split"], "domain": r["domain"],
                    "arm": "qwen_flags_16", "k": n_gen,
                    "y_true": [int(r[f]) for f in FLAG_NAMES],
                    "logits": probs, "probs": probs,
                    "t_wiretap_ms": round(tp_ms + td_ms, 3),
                    "raw_text": txt,
                })
                if len(wbuf) >= 25:
                    append_jsonl(wt_path, wbuf)
                    wbuf = []
                    mx.clear_cache()
            if wbuf:
                append_jsonl(wt_path, wbuf)

            # Baseline (e1) frozen_rosetta_k{8,16} and (e2) phase2b_strided_s4 packets
            rd = np.load(str(ROSETTA_CACHE))
            W_ros = mx.array(rd["W"].astype(np.float32))
            p2b_bridge = load_phase2b_bridge_only()
            ros_k8_dir = pkt_dir / "frozen_rosetta_k8"
            ros_k16_dir = pkt_dir / "frozen_rosetta_k16"
            p2b_dir = pkt_dir / "phase2b_strided_s4"
            for d in (ros_k8_dir, ros_k16_dir, p2b_dir):
                d.mkdir(parents=True, exist_ok=True)
            for i, r in enumerate(qa_test):
                p8, p16, pp = ros_k8_dir / f"{r['id']}.npy", ros_k16_dir / f"{r['id']}.npy", p2b_dir / f"{r['id']}.npy"
                if p8.exists() and p16.exists() and pp.exists():
                    continue
                if time.perf_counter() - t_hold0 >= args.max_chunk_seconds:
                    print(f"[stage3_qwen] Chunk cap during frozen baselines at {i}/{len(qa_test)}.", flush=True)
                    return
                ids = mx.array([q_tok.encode(r["passage"], add_special_tokens=False)], dtype=mx.int32)
                tok_e, h_mid, h_fin = qwen_hidden_36l(qwen, ids, return_embeds=True)
                # Weighted Rosetta L0 embeddings pooled to k=8, 16
                e_ros = mx.matmul(tok_e.astype(mx.float32), W_ros)
                z8 = pool_uniform_k(e_ros, 8)
                z16 = pool_uniform_k(e_ros, 16)
                # Phase 2B exact mid+final blend
                h_mid_n = h_mid * mx.rsqrt(mx.mean(h_mid * h_mid, axis=-1, keepdims=True) + 1e-6)
                h_fin_rms = mx.sqrt(mx.mean(h_fin * h_fin, axis=-1, keepdims=True) + 1e-6)
                h_blend = 0.5 * (h_fin + h_mid_n * h_fin_rms)
                zp2b = p2b_bridge.encode_wire(tok_e, h_blend, stride=4)
                mx.eval(z8, z16, zp2b)
                np.save(str(p8), np.array(z8[0].astype(mx.float16), dtype=np.float16))
                np.save(str(p16), np.array(z16[0].astype(mx.float16), dtype=np.float16))
                np.save(str(pp), np.array(zp2b[0].astype(mx.float16), dtype=np.float16))
            print(f"[stage3_qwen] Base texts & frozen baseline packets complete.", flush=True)

            # Time base cold sender summaries on 100 stratified test items (50 MT + 50 real_qa)
            done_base_lat = {(x["id"], x["arm"]) for x in load_jsonl(lat_path)}
            lat_items = mt_test[:50] + rq_test[:50]
            if any((r["id"], "qwen_summary_64") not in done_base_lat for r in lat_items):
                for w in lat_items[:5]:
                    _ = qwen_generate_text(qwen, q_tok, SUMMARY_PROMPT_16.format(passage=w["passage"]), 16)
                    _ = qwen_generate_text(qwen, q_tok, SUMMARY_PROMPT_64.format(passage=w["passage"]), 64)
                lbuf = []
                for idx, r in enumerate(lat_items):
                    p = r["passage"]
                    if time.perf_counter() - t_hold0 >= args.max_chunk_seconds:
                        if lbuf:
                            append_jsonl(lat_path, lbuf)
                        return
                    tr0 = time.perf_counter_ns()
                    _ = route_text(p)
                    t_reg = (time.perf_counter_ns() - tr0) / 1e6
                    n_ptok = len(q_tok.encode(p, add_special_tokens=False))
                    for arm, tmpl, cap in (
                        ("qwen_summary_16", SUMMARY_PROMPT_16, 16),
                        ("qwen_summary_64", SUMMARY_PROMPT_64, 64),
                    ):
                        if (r["id"], arm) in done_base_lat:
                            continue
                        _, tp_ms, td_ms, ng = qwen_generate_text(qwen, q_tok, tmpl.format(passage=p), cap)
                        lbuf.append({
                            "id": r["id"], "task": r["task"], "arm": arm, "k": ng,
                            "warmup": False, "n_passage_toks": n_ptok, "n_gen_toks_sender": ng,
                            "t_qwen_prefill_ms": round(tp_ms, 3), "t_qwen_decode_ms": round(td_ms, 3),
                            "t_qformer_ms": 0.0, "t_regex_ms": round(t_reg, 3), "t_wiretap_ms": 0.0,
                            "T_sender_ms": round(tp_ms + td_ms, 3),
                        })
                    if r["task"] == "handoff_mt" and (r["id"], "qwen_flags_16") not in done_base_lat:
                        _, tp_ms, td_ms, ng = qwen_generate_text(qwen, q_tok, FLAGS_PROMPT.format(passage=p), 28)
                        lbuf.append({
                            "id": r["id"], "task": r["task"], "arm": "qwen_flags_16", "k": ng,
                            "warmup": False, "n_passage_toks": n_ptok, "n_gen_toks_sender": ng,
                            "t_qwen_prefill_ms": round(tp_ms, 3), "t_qwen_decode_ms": round(td_ms, 3),
                            "t_qformer_ms": 0.0, "t_regex_ms": 0.0, "t_wiretap_ms": round(tp_ms + td_ms, 3),
                            "T_sender_ms": round(tp_ms + td_ms, 3),
                        })
                if lbuf:
                    append_jsonl(lat_path, lbuf)
            del p2b_bridge
            mx.clear_cache()

        # ---- PHASE B: Trained Hybrid Qwen3 (top-4 LoRA applied inside full 36L Qwen3!) ----
        if run_hyb:
            qwen_lora_w, qformer, wiretap = load_trained_bridge_parts(ckpt_dir)
            if qwen_lora_w:
                qwen.freeze()
                # Inject LoRA on last 4 layers (32..35) directly on Qwen3 (exact match to Stage 2!).
                linear_to_lora_layers(
                    qwen,
                    num_layers=len(qwen.model.layers) - QWEN_SPLIT_LAYER,
                    config={"rank": 16, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]},
                )
                qwen.update(tree_unflatten(list(qwen_lora_w.items())))
                mx.eval(qwen.parameters())
                print(f"[stage3_qwen] Applied {len(qwen_lora_w)} trained top-4 LoRA tensors onto full 36L Qwen3.", flush=True)

            h8_dir = pkt_dir / "hybrid_k8"
            h16_dir = pkt_dir / "hybrid_k16"
            h8_dir.mkdir(parents=True, exist_ok=True)
            h16_dir.mkdir(parents=True, exist_ok=True)

            # Encode packets + wiretap logits for ALL test + ood_hand items
            seen_ids: set[str] = set()
            all_target = []
            for r in qa_test + ood_hand:
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    all_target.append(r)

            done_wt = {(x["id"], x["arm"]) for x in load_jsonl(wt_path) if x["arm"] in ("hybrid_k8", "hybrid_k16")}
            wt_buf = []
            for r in all_target:
                f8, f16 = h8_dir / f"{r['id']}.npy", h16_dir / f"{r['id']}.npy"
                need_pkt = (r["task"] != "ood_hand") and (not f8.exists() or not f16.exists())
                need_wt = (r["task"] in ("handoff_mt", "ood_hand")) and (
                    (r["id"], "hybrid_k8") not in done_wt or (r["id"], "hybrid_k16") not in done_wt
                )
                if not need_pkt and not need_wt:
                    continue
                ids = mx.array([q_tok.encode(r["passage"], add_special_tokens=False)], dtype=mx.int32)
                h_fin = qwen_hidden_36l(qwen, ids, return_embeds=False)
                for k_val, out_d in ((8, h8_dir), (16, h16_dir)):
                    z = qformer(h_fin, k=k_val)
                    mx.eval(z)
                    if r["task"] != "ood_hand":
                        np.save(str(out_d / f"{r['id']}.npy"), np.array(z[0].astype(mx.float16), dtype=np.float16))
                    if r["task"] in ("handoff_mt", "ood_hand") and (r["id"], f"hybrid_k{k_val}") not in done_wt:
                        tw0 = time.perf_counter_ns()
                        wl = wiretap(z)
                        mx.eval(wl)
                        tw_ms = (time.perf_counter_ns() - tw0) / 1e6
                        lg = [round(float(x), 5) for x in np.array(wl[0]).tolist()]
                        pr = [round(float(x), 5) for x in sigmoid_np(np.array(wl[0])).tolist()]
                        wt_buf.append({
                            "id": r["id"], "split": r["split"], "domain": r["domain"],
                            "arm": f"hybrid_k{k_val}", "k": k_val,
                            "y_true": [int(r[f]) for f in FLAG_NAMES],
                            "logits": lg, "probs": pr,
                            "t_wiretap_ms": round(tw_ms, 5),
                            "raw_text": "",
                        })
                if len(wt_buf) >= 50:
                    append_jsonl(wt_path, wt_buf)
                    wt_buf = []
            if wt_buf:
                append_jsonl(wt_path, wt_buf)

            # Write shuffled_latent_k{8,16} wiretap control rows (derangement across same split!)
            done_shuf = {(x["id"], x["arm"]) for x in load_jsonl(wt_path) if x["arm"].startswith("shuffled_latent_")}
            if not done_shuf:
                sbuf = []
                wt_rows_all = load_jsonl(wt_path)
                for k_val in (8, 16):
                    for sp in ("test", "test_ood_hand"):
                        sub = [x for x in wt_rows_all if x["arm"] == f"hybrid_k{k_val}" and x["split"] == sp]
                        n = len(sub)
                        for idx, x in enumerate(sub):
                            donor = sub[(idx + max(1, n // 2)) % n]
                            sbuf.append({
                                "id": x["id"], "split": x["split"], "domain": x["domain"],
                                "arm": f"shuffled_latent_k{k_val}", "k": k_val,
                                "y_true": x["y_true"],
                                "logits": donor["logits"], "probs": donor["probs"],
                                "t_wiretap_ms": 0.0, "donor_id": donor["id"], "raw_text": "",
                            })
                append_jsonl(wt_path, sbuf)

            # Cold wall-clock sender timing on the EXACT same 100 stratified test items (5 warmup discarded)
            done_hyb_lat = {(x["id"], x["arm"]) for x in load_jsonl(lat_path)}
            lat_items = mt_test[:50] + rq_test[:50]
            if any((r["id"], "hybrid_k16") not in done_hyb_lat for r in lat_items):
                for w in lat_items[:5]:
                    ids = mx.array([q_tok.encode(w["passage"], add_special_tokens=False)], dtype=mx.int32)
                    hf = qwen_hidden_36l(qwen, ids)
                    for kv in (8, 16):
                        zz = qformer(hf, k=kv)
                        ww = wiretap(zz)
                        mx.eval(ww)
                lbuf = []
                for r in lat_items:
                    p = r["passage"]
                    ids = mx.array([q_tok.encode(p, add_special_tokens=False)], dtype=mx.int32)
                    t0_r = time.perf_counter_ns()
                    _ = route_text(p)
                    t_reg = (time.perf_counter_ns() - t0_r) / 1e6

                    t0_p = time.perf_counter_ns()
                    hf = qwen_hidden_36l(qwen, ids)
                    mx.eval(hf)
                    t_pre = (time.perf_counter_ns() - t0_p) / 1e6

                    for kv in (8, 16):
                        arm = f"hybrid_k{kv}"
                        if (r["id"], arm) in done_hyb_lat:
                            continue
                        t0_q = time.perf_counter_ns()
                        zz = qformer(hf, k=kv)
                        mx.eval(zz)
                        t_qf = (time.perf_counter_ns() - t0_q) / 1e6

                        # Wiretap standalone micro-benchmark (10 synced calls median for sub-0.1ms precision)
                        w_times = []
                        for _ in range(10):
                            t0_w = time.perf_counter_ns()
                            wl = wiretap(zz)
                            mx.eval(wl)
                            w_times.append((time.perf_counter_ns() - t0_w) / 1e6)
                        t_wt = float(np.median(w_times))

                        lbuf.append({
                            "id": r["id"], "task": r["task"], "arm": arm, "k": kv,
                            "warmup": False, "n_passage_toks": int(ids.shape[1]), "n_gen_toks_sender": 0,
                            "t_qwen_prefill_ms": round(t_pre, 3), "t_qwen_decode_ms": 0.0,
                            "t_qformer_ms": round(t_qf, 3), "t_regex_ms": round(t_reg, 3), "t_wiretap_ms": round(t_wt, 5),
                            "T_sender_ms": round(t_pre + t_qf + t_reg + t_wt, 3),
                        })
                append_jsonl(lat_path, lbuf)
                print(f"[stage3_qwen] Saved cold hybrid_k{{8,16}} sender latencies ({len(lbuf)} rows).", flush=True)

        check_mem(mx, "stage3_qwen_end", log=True)
        del qwen
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
