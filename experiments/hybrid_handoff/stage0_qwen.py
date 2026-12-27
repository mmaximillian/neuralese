"""Stage 0a (Qwen3-only subprocess): G0-2 cold latency check + val summary generation.

Also optionally caches a tiny train-only slice (80 train rows + `qwen_top4.safetensors`)
inside `tmp_smoke_cache/` in the SAME single lock hold so Stage 2 memory smoke never
needs to reload Qwen3!

STRICT: NEVER loads `test` or `wiretap_ood_hand`!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache

from common import (
    HERE,
    QWEN_ID,
    SUMMARY_PROMPT_16,
    SUMMARY_PROMPT_64,
    append_jsonl,
    assert_train_only,
    assert_val_only,
    check_mem,
    gpu_lock,
    load_handoff_mt,
    load_jsonl,
    load_real_qa,
    make_summary_dict,
    set_mlx_limits,
)
from entity_router import route_text
from model_hybrid import QWEN_SPLIT_LAYER, extract_and_save_qwen_top4


def qwen_prefill_only(qwen, s_ids: mx.array) -> mx.array:
    inner = qwen.model
    h = inner.embed_tokens(s_ids)
    mask = create_attention_mask(h, None)
    for layer in inner.layers:
        h = layer(h, mask, None)
    return inner.norm(h)


def qwen_forward_capture_h32(qwen, s_ids: mx.array, split_layer: int = QWEN_SPLIT_LAYER) -> mx.array:
    inner = qwen.model
    h = inner.embed_tokens(s_ids)
    mask = create_attention_mask(h, None)
    for idx, layer in enumerate(inner.layers):
        if idx == split_layer:
            return h
        h = layer(h, mask, None)
    return h


def qwen_generate_summary(
    qwen,
    tok,
    prompt_text: str,
    max_new_tokens: int,
) -> tuple[str, float, float, int]:
    """Cold KV-cached greedy generation with exact synced prefill & decode ms."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-smoke-train", action="store_true", help="Also cache 80 train-only H_32 + qwen_top4.safetensors")
    parser.add_argument("--max-chunk-seconds", type=int, default=780)
    args = parser.parse_args()

    set_mlx_limits(mx)
    out_dir = HERE / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    lat_path = out_dir / "stage0_latency.jsonl"
    sum_path = out_dir / "stage0_val_summaries.jsonl"

    # VAL ONLY — test & ood_hand are NEVER loaded!
    mt_val = load_handoff_mt(("val",))
    rq_val = load_real_qa(("val",))
    assert_val_only(mt_val)
    assert_val_only(rq_val)
    all_val = mt_val + rq_val
    print(f"[stage0_qwen] Loaded VAL only: handoff_mt={len(mt_val)}, real_qa={len(rq_val)}")

    # Resume support for summaries
    done_sum_ids = {r["id"] for r in load_jsonl(sum_path)}
    need_sum = [r for r in all_val if r["id"] not in done_sum_ids]
    print(f"[stage0_qwen] Summaries done={len(done_sum_ids)}, remaining={len(need_sum)}")

    with gpu_lock("stage0_qwen") as lock_info:
        t_hold0 = lock_info["hold_start"]
        t0 = time.perf_counter()
        qwen, q_tok = mlx_load(QWEN_ID)
        print(f"[stage0_qwen] Loaded {QWEN_ID} in {time.perf_counter() - t0:.1f}s")
        check_mem(mx, "qwen_loaded", log=True)

        # --- 1) G0-2 Cold Latency Profile on 60 stratified val items (30 MT + 30 real_qa) ---
        if not lat_path.exists():
            lat_items = mt_val[:30] + rq_val[:30]
            # 5 warmup items discarded
            for w in lat_items[:5]:
                ids = mx.array([q_tok.encode(w["passage"], add_special_tokens=False)], dtype=mx.int32)
                h = qwen_prefill_only(qwen, ids)
                mx.eval(h)
                _ = qwen_generate_summary(qwen, q_tok, SUMMARY_PROMPT_16.format(passage=w["passage"]), 16)
                _ = qwen_generate_summary(qwen, q_tok, SUMMARY_PROMPT_64.format(passage=w["passage"]), 64)
            print("[stage0_qwen] Warmup done (5 items). Profiling 60 val items...", flush=True)

            lat_rows = []
            for idx, r in enumerate(lat_items):
                p = r["passage"]
                # Raw prefill only (parallel pass, exact sender cost before Q-Former)
                ids = mx.array([q_tok.encode(p, add_special_tokens=False)], dtype=mx.int32)
                tp0 = time.perf_counter_ns()
                h = qwen_prefill_only(qwen, ids)
                mx.eval(h)
                t_pref_raw_ms = (time.perf_counter_ns() - tp0) / 1e6

                tr0 = time.perf_counter_ns()
                _ = route_text(p)
                t_regex_ms = (time.perf_counter_ns() - tr0) / 1e6

                lat_rows.append({
                    "id": r["id"], "task": r["task"], "arm": "qwen_prefill_only",
                    "n_passage_toks": int(ids.shape[1]), "gen_tokens": 0,
                    "t_qwen_prefill_ms": round(t_pref_raw_ms, 3), "t_qwen_decode_ms": 0.0,
                    "t_regex_ms": round(t_regex_ms, 3), "T_sender_ms": round(t_pref_raw_ms, 3),
                    "summary_text": "",
                })
                for arm, tmpl, cap in (("qwen_summary_16", SUMMARY_PROMPT_16, 16), ("qwen_summary_64", SUMMARY_PROMPT_64, 64)):
                    txt, tp_ms, td_ms, n_gen = qwen_generate_summary(qwen, q_tok, tmpl.format(passage=p), cap)
                    lat_rows.append({
                        "id": r["id"], "task": r["task"], "arm": arm,
                        "n_passage_toks": int(ids.shape[1]), "gen_tokens": n_gen,
                        "t_qwen_prefill_ms": round(tp_ms, 3), "t_qwen_decode_ms": round(td_ms, 3),
                        "t_regex_ms": round(t_regex_ms, 3), "T_sender_ms": round(tp_ms + td_ms, 3),
                        "summary_text": txt,
                    })
                if (idx + 1) % 20 == 0:
                    print(f"  [lat {idx+1}/60] elapsed={time.perf_counter()-t_hold0:.1f}s", flush=True)
                    check_mem(mx, f"lat_{idx+1}", log=False)
            append_jsonl(lat_path, lat_rows)

            # Compute & print G0-2 summary
            by_arm = {a: [x["T_sender_ms"] for x in lat_rows if x["arm"] == a] for a in ("qwen_prefill_only", "qwen_summary_16", "qwen_summary_64")}
            s_pref = make_summary_dict(by_arm["qwen_prefill_only"])
            s_16 = make_summary_dict(by_arm["qwen_summary_16"])
            s_64 = make_summary_dict(by_arm["qwen_summary_64"])
            g02_ratio_16 = s_16["median"] / max(s_pref["median"], 1e-6)
            g02_ratio_64 = s_64["median"] / max(s_pref["median"], 1e-6)
            g02_pass = (g02_ratio_64 >= 3.0) and (g02_ratio_16 >= 1.5)
            g02_meta = {
                "qwen_prefill_only_ms": s_pref,
                "qwen_summary_16_ms": s_16,
                "qwen_summary_64_ms": s_64,
                "ratio_16_over_prefill": round(g02_ratio_16, 3),
                "ratio_64_over_prefill": round(g02_ratio_64, 3),
                "G0_2_PASS": bool(g02_pass),
            }
            (out_dir / "stage0_g02.json").write_text(json.dumps(g02_meta, indent=2) + "\n")
            print("[G0-2]", json.dumps(g02_meta, indent=2), flush=True)
            mx.clear_cache()

        # --- 2) Generate val summaries (16 & 64 tok) for G0-1 comparison ---
        batch_rows = []
        completed_all = True
        for i, r in enumerate(need_sum):
            if time.perf_counter() - t_hold0 >= args.max_chunk_seconds:
                print(f"[stage0_qwen] Reached chunk budget ({args.max_chunk_seconds}s) at {i}/{len(need_sum)}; saving & releasing lock.", flush=True)
                completed_all = False
                break
            p = r["passage"]
            s16, p16, d16, n16 = qwen_generate_summary(qwen, q_tok, SUMMARY_PROMPT_16.format(passage=p), 16)
            s64, p64, d64, n64 = qwen_generate_summary(qwen, q_tok, SUMMARY_PROMPT_64.format(passage=p), 64)
            batch_rows.append({
                "id": r["id"], "task": r["task"], "split": r["split"],
                "summary_16": s16, "gen_16": n16, "t16_ms": round(p16 + d16, 3),
                "summary_64": s64, "gen_64": n64, "t64_ms": round(p64 + d64, 3),
            })
            if len(batch_rows) >= 25:
                append_jsonl(sum_path, batch_rows)
                batch_rows = []
                mx.clear_cache()
                check_mem(mx, f"sum_{len(done_sum_ids)+i+1}", log=True)
        if batch_rows:
            append_jsonl(sum_path, batch_rows)
        print(f"[stage0_qwen] Summaries completed_all={completed_all} total_saved={len(load_jsonl(sum_path))}/{len(all_val)}", flush=True)

        # --- 3) Optional tiny TRAIN-ONLY cache for Stage 2 10-step memory smoke ---
        if args.cache_smoke_train and completed_all:
            smoke_cache = HERE / "tmp_smoke_cache"
            h32_dir = smoke_cache / "h32"
            h32_dir.mkdir(parents=True, exist_ok=True)
            if not (smoke_cache / "qwen_top4.safetensors").exists():
                extract_and_save_qwen_top4(qwen, smoke_cache, start_layer=QWEN_SPLIT_LAYER)
                print(f"[stage0_qwen] Saved detached qwen_top4.safetensors -> {smoke_cache}", flush=True)
            mt_tr = load_handoff_mt(("train",))[:48]
            rq_tr = load_real_qa(("train",))[:48]
            smoke_tr = mt_tr + rq_tr
            assert_train_only(smoke_tr)
            for r in smoke_tr:
                fp = h32_dir / f"{r['id']}.npy"
                if fp.exists():
                    continue
                ids = mx.array([q_tok.encode(r["passage"], add_special_tokens=False)], dtype=mx.int32)
                h32 = qwen_forward_capture_h32(qwen, ids, split_layer=QWEN_SPLIT_LAYER).astype(mx.bfloat16)
                mx.eval(h32)
                np.save(str(fp), np.array(h32[0].astype(mx.float16), dtype=np.float16))
            (smoke_cache / "smoke_ids.json").write_text(json.dumps([r["id"] for r in smoke_tr], indent=2) + "\n")
            print(f"[stage0_qwen] Cached {len(smoke_tr)} TRAIN-ONLY H_32 states -> {h32_dir}", flush=True)

        check_mem(mx, "stage0_qwen_end", log=True)
        del qwen
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
