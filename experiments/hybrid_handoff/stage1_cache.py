"""Stage 1 (Qwen3-only subprocess): Cache H_32 hidden states + detached qwen_top4.

Runs ONE parallel forward pass per unique passage across:
- `data_real_qa.jsonl` (`train` + `val` + `test`)
- `data_handoff_mt.jsonl` (`train` + `val` + `test`)
- `data_wiretap_ood_hand.jsonl` (`test_ood_hand`)

Saves `state_cache/qwen_top4.safetensors` (~0.81 GB bf16) and `state_cache/h32/<id>.npy`
(`float16`, ~2.5-3.0 GB total on disk). Strictly resumable in <= 13m chunks under
`experiments/concept_gap/.gpu.lock`.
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

from common import (
    HERE,
    QWEN_ID,
    check_mem,
    gpu_lock,
    load_handoff_mt,
    load_ood_hand,
    load_real_qa,
    set_mlx_limits,
)
from model_hybrid import QWEN_SPLIT_LAYER, extract_and_save_qwen_top4


def capture_h32(qwen, s_ids: mx.array, split_layer: int = QWEN_SPLIT_LAYER) -> mx.array:
    inner = qwen.model
    h = inner.embed_tokens(s_ids)
    mask = create_attention_mask(h, None)
    for idx, layer in enumerate(inner.layers):
        if idx == split_layer:
            return h
        h = layer(h, mask, None)
    return h


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-chunk-seconds", type=int, default=780)
    args = parser.parse_args()

    set_mlx_limits(mx)
    cache_dir = HERE / "state_cache"
    h32_dir = cache_dir / "h32"
    h32_dir.mkdir(parents=True, exist_ok=True)

    rows = (
        load_real_qa(("train", "val", "test"))
        + load_handoff_mt(("train", "val", "test"))
        + load_ood_hand()
    )
    need = [r for r in rows if not (h32_dir / f"{r['id']}.npy").exists()]
    print(f"[stage1_cache] Total rows={len(rows)}, cached={len(rows)-len(need)}, remaining={len(need)}")
    if not need and (cache_dir / "qwen_top4.safetensors").exists():
        print("[stage1_cache] Everything already cached!")
        return

    with gpu_lock("stage1_cache") as lock_info:
        t_hold0 = lock_info["hold_start"]
        t0 = time.perf_counter()
        qwen, q_tok = mlx_load(QWEN_ID)
        print(f"[stage1_cache] Loaded {QWEN_ID} in {time.perf_counter()-t0:.1f}s")
        check_mem(mx, "loaded", log=True)

        if not (cache_dir / "qwen_top4.safetensors").exists():
            extract_and_save_qwen_top4(qwen, cache_dir, start_layer=QWEN_SPLIT_LAYER)
            print(f"[stage1_cache] Saved qwen_top4.safetensors -> {cache_dir}", flush=True)

        total_bytes = 0
        done_now = 0
        for i, r in enumerate(need):
            if time.perf_counter() - t_hold0 >= args.max_chunk_seconds:
                print(f"[stage1_cache] Reached chunk cap at {i}/{len(need)}; releasing lock.", flush=True)
                break
            ids = mx.array([q_tok.encode(r["passage"], add_special_tokens=False)], dtype=mx.int32)
            h32 = capture_h32(qwen, ids, split_layer=QWEN_SPLIT_LAYER)
            arr = np.array(h32[0].astype(mx.float16), dtype=np.float16)
            mx.eval(h32)
            np.save(str(h32_dir / f"{r['id']}.npy"), arr)
            total_bytes += arr.nbytes
            done_now += 1
            if done_now % 500 == 0:
                mx.clear_cache()
                print(f"  [cache {done_now}/{len(need)}] +{total_bytes/1e9:.2f}GB elapsed={time.perf_counter()-t_hold0:.1f}s", flush=True)
                check_mem(mx, f"c_{done_now}", log=False)

        rem = sum(1 for r in rows if not (h32_dir / f"{r['id']}.npy").exists())
        disk_gb = sum(p.stat().st_size for p in h32_dir.glob("*.npy")) / 1e9
        meta = {"total": len(rows), "remaining": rem, "h32_disk_gb": round(disk_gb, 3)}
        (cache_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"[stage1_cache] Done chunk: cached_now={done_now}, remaining={rem}, h32_disk={disk_gb:.2f}GB", flush=True)
        check_mem(mx, "end", log=True)
        del qwen
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
