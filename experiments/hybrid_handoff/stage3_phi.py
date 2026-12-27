"""Stage 3b (Phi-4-only subprocess): Full test evaluation + receiver wall-clock timing.

Evaluates ALL arms cleanly on `handoff_mt test` (`384`) + `real_qa test` (`400`)
with strictly ONE 4B model loaded at a time:
- Base Phi-4 arms (LoRA OFF):
  `no_context_base`, `entities_only_base`, `entities_ctx_base`, `full_text_base`,
  `qwen_summary_16`, `qwen_summary_16_ent`, `qwen_summary_64`, `qwen_summary_64_ent`,
  `frozen_rosetta_k8`, `frozen_rosetta_k16`
- Phase 2B Phi-4 LoRA arms (`checkpoints/phase2b_full/best`, read-only):
  `phase2b_strided_s4`, `phase2b_strided_s4_no_ent`
- Trained Hybrid Phi-4 Reader LoRA arms (`ckpt_full`):
  `full_text_lora`, `qwen_summary_64_ent_lora`, `entities_only_lora`,
  `hybrid_k8`, `hybrid_k16`, `hybrid_no_ent_k8`, `hybrid_no_ent_k16`,
  `shuffled_latent_k8`, `shuffled_latent_k16`, `random_latent_k8`, `random_latent_k16`

Also times receiver prefill + decode (`t_phi_prefill_ms`, `t_phi_decode_ms`) on the
EXACT SAME 100 stratified test items (`50` MT + `50` real_qa, 5 warmup discarded) and
merges with `stage3_sender_latency.jsonl` into `out/eval_latency_raw.jsonl`!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten
from mlx_lm import load as mlx_load
from mlx_lm.tuner.utils import linear_to_lora_layers

from common import (
    HERE,
    PHASE2B_CKPT,
    PHI_ID,
    append_jsonl,
    check_mem,
    gpu_lock,
    load_handoff_mt,
    load_jsonl,
    load_real_qa,
    make_eval_qa_prompt,
    match,
    set_mlx_limits,
    squad_f1,
)
from model_hybrid import phi_generate_greedy

BASE_ARMS = (
    "no_context_base",
    "entities_only_base",
    "entities_ctx_base",
    "full_text_base",
    "qwen_summary_16",
    "qwen_summary_16_ent",
    "qwen_summary_64",
    "qwen_summary_64_ent",
    "frozen_rosetta_k8",
    "frozen_rosetta_k16",
)
P2B_ARMS = ("phase2b_strided_s4", "phase2b_strided_s4_no_ent")
HYB_ARMS = (
    "full_text_lora",
    "qwen_summary_64_ent_lora",
    "entities_only_lora",
    "hybrid_k8",
    "hybrid_k16",
    "hybrid_no_ent_k8",
    "hybrid_no_ent_k16",
    "shuffled_latent_k8",
    "shuffled_latent_k16",
    "random_latent_k8",
    "random_latent_k16",
)


def load_pkt(pkt_dir: Path, folder: str, item_id: str) -> mx.array:
    arr = np.load(str(pkt_dir / folder / f"{item_id}.npy"))
    return mx.array(arr[None, :, :], dtype=mx.float32)


def make_soft_for_arm(
    arm: str,
    row: dict[str, Any],
    all_rows_by_task: dict[str, list[dict[str, Any]]],
    pkt_dir: Path,
    rng: np.random.Generator,
    receiver_rms: float,
) -> tuple[mx.array | None, int, str]:
    iid = row["id"]
    if arm == "frozen_rosetta_k8":
        z = load_pkt(pkt_dir, "frozen_rosetta_k8", iid)
        return z, 8, ""
    if arm == "frozen_rosetta_k16":
        z = load_pkt(pkt_dir, "frozen_rosetta_k16", iid)
        return z, 16, ""
    if arm.startswith("phase2b_strided_s4"):
        z = load_pkt(pkt_dir, "phase2b_strided_s4", iid)
        return z, int(z.shape[1]), ""
    if arm in ("hybrid_k8", "hybrid_no_ent_k8"):
        return load_pkt(pkt_dir, "hybrid_k8", iid), 8, ""
    if arm in ("hybrid_k16", "hybrid_no_ent_k16"):
        return load_pkt(pkt_dir, "hybrid_k16", iid), 16, ""
    if arm.startswith("shuffled_latent_k"):
        k_val = 8 if arm.endswith("8") else 16
        pool = all_rows_by_task[row["task"]]
        idx = next(i for i, x in enumerate(pool) if x["id"] == iid)
        donor = pool[(idx + max(1, len(pool) // 2)) % len(pool)]
        return load_pkt(pkt_dir, f"hybrid_k{k_val}", donor["id"]), k_val, donor["id"]
    if arm.startswith("random_latent_k"):
        k_val = 8 if arm.endswith("8") else 16
        noise = rng.standard_normal((1, k_val, 3072)).astype(np.float32)
        noise = noise / (np.sqrt(np.mean(noise * noise, axis=-1, keepdims=True)) + 1e-6) * receiver_rms
        return mx.array(noise, dtype=mx.float32), k_val, "gaussian"
    return None, 0, ""


def apply_phi_lora_from_adapter(phi, adapter_path: Path, prefix: str, rank: int, scale: float) -> None:
    phi.freeze()
    linear_to_lora_layers(
        phi,
        num_layers=len(phi.layers),
        config={
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
            "keys": ["self_attn.qkv_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        },
    )
    ad = mx.load(str(adapter_path))
    sub = [(k[len(prefix):], v) for k, v in ad.items() if k.startswith(prefix)]
    phi.update(tree_unflatten(sub))
    mx.eval(phi.parameters())


def eval_arm_group(
    group_name: str,
    arms: tuple[str, ...],
    phi_mode: str,
    ckpt_dir: Path,
    qa_test: list[dict[str, Any]],
    by_task: dict[str, list[dict[str, Any]]],
    sum_map: dict[str, dict[str, Any]],
    pkt_dir: Path,
    qa_path: Path,
    lat_out_path: Path,
    sender_lat_map: dict[tuple[str, str], dict[str, Any]],
    lat_items: list[dict[str, Any]],
    receiver_rms: float,
    max_chunk_seconds: int,
) -> bool:
    done_keys = {(r["id"], r["arm"]) for r in load_jsonl(qa_path)}
    need_any = any((r["id"], a) not in done_keys for a in arms for r in qa_test)
    done_lat = {(r["id"], r["arm"]) for r in load_jsonl(lat_out_path)}
    time_arms = [a for a in arms if a in ("full_text_base", "qwen_summary_16", "qwen_summary_16_ent", "qwen_summary_64", "qwen_summary_64_ent", "hybrid_k8", "hybrid_k16")]
    need_lat = any((r["id"], a) not in done_lat for a in time_arms for r in lat_items)
    if not need_any and not need_lat:
        print(f"[stage3_phi:{group_name}] Already complete.")
        return True

    rng = np.random.default_rng(20261226)
    with gpu_lock(f"stage3_phi_{group_name}") as lock_info:
        t_hold0 = lock_info["hold_start"]
        phi, p_tok = mlx_load(PHI_ID)
        if phi_mode == "phase2b":
            cfg = json.loads((PHASE2B_CKPT / "config.json").read_text())
            apply_phi_lora_from_adapter(
                phi, PHASE2B_CKPT / "adapter.safetensors", "receiver.",
                rank=int(cfg["receiver_lora_rank"]), scale=float(cfg["receiver_lora_scale"]),
            )
            print(f"[stage3_phi:{group_name}] Applied Phase 2B receiver LoRA.")
        elif phi_mode == "hybrid":
            st = json.loads((ckpt_dir / "state.json").read_text())
            apply_phi_lora_from_adapter(
                phi, ckpt_dir / "adapter.safetensors", "phi.",
                rank=int(st["phi_lora_rank"]), scale=1.0,
            )
            print(f"[stage3_phi:{group_name}] Applied trained Hybrid Phi-4 reader LoRA.")
        check_mem(mx, f"{group_name}_loaded", log=True)

        buf = []
        hit_cap = False
        for arm in arms:
            t_a = time.perf_counter()
            n_run = 0
            for r in qa_test:
                if time.perf_counter() - t_hold0 >= max_chunk_seconds:
                    hit_cap = True
                    break
                if (r["id"], arm) in done_keys:
                    continue
                sm = sum_map[r["id"]]
                stxt = sm["summary_16"] if "16" in arm else (sm["summary_64"] if "64" in arm else "")
                prompt, uses_soft = make_eval_qa_prompt(r, arm, summary_text=stxt)
                soft, k_vec, donor_id = (
                    make_soft_for_arm(arm, r, by_task, pkt_dir, rng, receiver_rms) if uses_soft else (None, 0, "")
                )
                raw_out, _tp, _td, _ng = phi_generate_greedy(phi, p_tok, prompt, soft_tokens=soft, max_new_tokens=20)
                ent_toks = len(p_tok.encode(r["entities_str"], add_special_tokens=False)) if ("ent" in arm or arm.startswith("hybrid_k") or arm.startswith("shuffled") or arm.startswith("random") or arm.startswith("frozen_rosetta_k") or arm == "phase2b_strided_s4" or arm == "entities_only") else 0
                # Exact raw payload bytes: 1 bf16 vector = 6144 bytes; UTF-8 bytes for text.
                vec_bytes = k_vec * 3072 * 2
                txt_bytes = len((stxt + (r["entities_str"] if ent_toks else "") + (r["passage"] if arm.startswith("full_text") else "")).encode("utf-8"))
                buf.append({
                    "id": r["id"], "task": r["task"], "split": r["split"], "cluster": r["cluster"],
                    "qtype": r.get("qtype", ""), "source": r.get("source", r.get("domain", "")),
                    "ans_in_entities": int(r["ans_in_entities"]), "arm": arm, "k": int(k_vec),
                    "raw_output": raw_out, "golds": r["golds"],
                    "correct": int(match(raw_out, r["golds"])),
                    "f1": round(squad_f1(raw_out, r["golds"]), 4),
                    "n_entities": int(r["n_entities"]), "entity_tokens": int(ent_toks),
                    "payload_bytes": int(vec_bytes + txt_bytes), "donor_id": donor_id,
                })
                n_run += 1
                if len(buf) >= 100:
                    append_jsonl(qa_path, buf)
                    buf = []
            if buf:
                append_jsonl(qa_path, buf)
                buf = []
            mx.clear_cache()
            print(f"[stage3_phi:{group_name}] arm={arm:26s} ran={n_run} in {time.perf_counter()-t_a:.1f}s", flush=True)
            if hit_cap:
                break

        # End-to-end receiver timing pass on stratified 100 test items (5 warmup discarded)
        if not hit_cap and need_lat:
            lbuf = []
            for arm in time_arms:
                if not any((r["id"], arm) not in done_lat for r in lat_items):
                    continue
                # 5 warmup items discarded
                for w in lat_items[:5]:
                    sm = sum_map[w["id"]]
                    stxt = sm["summary_16"] if "16" in arm else (sm["summary_64"] if "64" in arm else "")
                    pr, us = make_eval_qa_prompt(w, arm, summary_text=stxt)
                    sf, _, _ = make_soft_for_arm(arm, w, by_task, pkt_dir, rng, receiver_rms) if us else (None, 0, "")
                    _ = phi_generate_greedy(phi, p_tok, pr, soft_tokens=sf, max_new_tokens=20, sync_timing=True)

                for r in lat_items:
                    if (r["id"], arm) in done_lat:
                        continue
                    sm = sum_map[r["id"]]
                    stxt = sm["summary_16"] if "16" in arm else (sm["summary_64"] if "64" in arm else "")
                    pr, us = make_eval_qa_prompt(r, arm, summary_text=stxt)
                    sf, kv, _ = make_soft_for_arm(arm, r, by_task, pkt_dir, rng, receiver_rms) if us else (None, 0, "")
                    _, tp_ms, td_ms, ng_phi = phi_generate_greedy(phi, p_tok, pr, soft_tokens=sf, max_new_tokens=20, sync_timing=True)
                    base_arm = arm.replace("_ent", "") if arm.startswith("qwen_summary_") else arm
                    sl = sender_lat_map.get((r["id"], base_arm), {})
                    t_pre_q = float(sl.get("t_qwen_prefill_ms", 0.0))
                    t_dec_q = float(sl.get("t_qwen_decode_ms", 0.0))
                    t_qf = float(sl.get("t_qformer_ms", 0.0))
                    t_reg = float(sl.get("t_regex_ms", 0.0)) if ("ent" in arm or arm.startswith("hybrid_k")) else 0.0
                    t_wt = float(sl.get("t_wiretap_ms", 0.0))
                    t_send = t_pre_q + t_dec_q + t_qf + t_reg + t_wt if arm != "full_text_base" else 0.0
                    lbuf.append({
                        "id": r["id"], "task": r["task"], "arm": arm, "k": int(kv), "warmup": False,
                        "n_passage_toks": int(sl.get("n_passage_toks", 0)),
                        "n_entity_toks": len(p_tok.encode(r["entities_str"], add_special_tokens=False)) if ("ent" in arm or arm.startswith("hybrid_k")) else 0,
                        "n_gen_toks_sender": int(sl.get("n_gen_toks_sender", 0)),
                        "n_gen_toks_phi": int(ng_phi),
                        "t_qwen_prefill_ms": round(t_pre_q, 3),
                        "t_qwen_decode_ms": round(t_dec_q, 3),
                        "t_qformer_ms": round(t_qf, 3),
                        "t_regex_ms": round(t_reg, 3),
                        "t_wiretap_ms": round(t_wt, 5),
                        "T_sender_ms": round(t_send, 3),
                        "t_phi_prefill_ms": round(tp_ms, 3),
                        "t_phi_decode_ms": round(td_ms, 3),
                        "T_e2e_ms": round(t_send + tp_ms + td_ms, 3),
                        "peak_rss_gb": round(check_mem(mx, f"lat_{arm}", log=False)["rss_max_gb"], 3),
                    })
            if lbuf:
                append_jsonl(lat_out_path, lbuf)
                print(f"[stage3_phi:{group_name}] Saved {len(lbuf)} e2e latency rows.", flush=True)

        check_mem(mx, f"{group_name}_end", log=True)
        del phi
        gc.collect()
        mx.clear_cache()
        return not hit_cap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=str, default="ckpt_full")
    parser.add_argument("--group", choices=["base", "phase2b", "hybrid", "all"], default="all")
    parser.add_argument("--max-chunk-seconds", type=int, default=780)
    args = parser.parse_args()

    set_mlx_limits(mx)
    out_dir = HERE / "out"
    pkt_dir = HERE / "tmp_test_packets"
    ckpt_dir = HERE / args.ckpt_dir
    qa_path = out_dir / "eval_qa_raw.jsonl"
    lat_out_path = out_dir / "eval_latency_raw.jsonl"

    mt_test = load_handoff_mt(("test",))
    rq_test = load_real_qa(("test",))
    qa_test = mt_test + rq_test
    by_task = {"handoff_mt": mt_test, "real_qa": rq_test}
    lat_items = mt_test[:50] + rq_test[:50]
    sum_map = {r["id"]: r for r in load_jsonl(out_dir / "stage3_test_summaries.jsonl")}
    sender_lat_map = {(r["id"], r["arm"]): r for r in load_jsonl(out_dir / "stage3_sender_latency.jsonl")}
    st = json.loads((ckpt_dir / "state.json").read_text())
    receiver_rms = float(st.get("receiver_rms", 0.1758))

    groups = []
    if args.group in ("base", "all"):
        groups.append(("base", BASE_ARMS, "base"))
    if args.group in ("phase2b", "all"):
        groups.append(("phase2b", P2B_ARMS, "phase2b"))
    if args.group in ("hybrid", "all"):
        groups.append(("hybrid", HYB_ARMS, "hybrid"))

    for g_name, arms, mode in groups:
        ok = eval_arm_group(
            g_name, arms, mode, ckpt_dir, qa_test, by_task, sum_map, pkt_dir,
            qa_path, lat_out_path, sender_lat_map, lat_items, receiver_rms, args.max_chunk_seconds,
        )
        if not ok:
            print(f"[stage3_phi] Stopped cleanly at chunk cap in group={g_name}; re-run to resume.")
            return


if __name__ == "__main__":
    main()
