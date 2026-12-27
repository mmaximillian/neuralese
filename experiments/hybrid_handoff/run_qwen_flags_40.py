"""Untruncated Qwen3-4B explicit JSON flag baseline (`qwen_flags_40`, max_new_tokens=48).

Fairness fix: original `qwen_flags_16` (max_new_tokens=28) truncated 464/464 rows right
before the digit of `flag_contradiction` (leaving contradiction AUROC at 0.50).
Saves clean untruncated rows as `arm='qwen_flags_40'` in `out/eval_wiretap_raw.jsonl`
and `out/stage3_sender_latency.jsonl`.
"""

from __future__ import annotations

import gc
import time

import mlx.core as mx
from mlx_lm import load as mlx_load

from common import (
    FLAG_NAMES,
    FLAGS_PROMPT,
    HERE,
    QWEN_ID,
    append_jsonl,
    check_mem,
    gpu_lock,
    load_handoff_mt,
    load_jsonl,
    load_ood_hand,
    set_mlx_limits,
)
from stage3_qwen import parse_json_flags, qwen_generate_text


def main() -> None:
    set_mlx_limits(mx)
    out_dir = HERE / "out"
    wt_path = out_dir / "eval_wiretap_raw.jsonl"
    lat_path = out_dir / "stage3_sender_latency.jsonl"

    mt_test = load_handoff_mt(("test",))
    ood_hand = load_ood_hand()
    wt_test = mt_test + ood_hand
    done = {r["id"] for r in load_jsonl(wt_path) if r["arm"] == "qwen_flags_40"}
    need = [r for r in wt_test if r["id"] not in done]
    print(f"[qwen_flags_40] total={len(wt_test)}, done={len(done)}, remaining={len(need)}")
    if not need:
        return

    with gpu_lock("qwen_flags_40") as lock_info:
        t_hold0 = lock_info["hold_start"]
        qwen, q_tok = mlx_load(QWEN_ID)
        check_mem(mx, "loaded", log=True)
        # 5 warmup discarded
        for w in need[:5]:
            _ = qwen_generate_text(qwen, q_tok, FLAGS_PROMPT.format(passage=w["passage"]), 48)
        buf = []
        trunc = 0
        for i, r in enumerate(need):
            if time.perf_counter() - t_hold0 >= 780:
                print(f"[qwen_flags_40] Hit 780s cap at {i}/{len(need)}; saving & releasing lock.", flush=True)
                break
            txt, tp_ms, td_ms, ng = qwen_generate_text(qwen, q_tok, FLAGS_PROMPT.format(passage=r["passage"]), 48)
            if ng >= 48:
                trunc += 1
            probs = parse_json_flags(txt)
            buf.append({
                "id": r["id"], "split": r["split"], "domain": r["domain"],
                "arm": "qwen_flags_40", "k": ng,
                "y_true": [int(r[f]) for f in FLAG_NAMES],
                "logits": probs, "probs": probs,
                "t_wiretap_ms": round(tp_ms + td_ms, 3),
                "raw_text": txt,
            })
            if len(buf) >= 25:
                append_jsonl(wt_path, buf)
                buf = []
                mx.clear_cache()
        if buf:
            append_jsonl(wt_path, buf)
        print(f"[qwen_flags_40] Done! truncated_at_48={trunc}", flush=True)
        del qwen
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
