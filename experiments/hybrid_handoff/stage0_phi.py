"""Stage 0b (Phi-4-only subprocess): G0-1 headroom check on VAL only.

Evaluates:
- `no_context_base`
- `entities_only_base`
- `entities_ctx_base`
- `full_text_base`
- `qwen_summary_16`, `qwen_summary_16_ent`
- `qwen_summary_64`, `qwen_summary_64_ent`

STRICT: NEVER loads `test` or `wiretap_ood_hand`!
"""

from __future__ import annotations

import gc
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load as mlx_load

from common import (
    HERE,
    PHI_ID,
    append_jsonl,
    assert_val_only,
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

ARMS = (
    "no_context_base",
    "entities_only_base",
    "entities_ctx_base",
    "full_text_base",
    "qwen_summary_16",
    "qwen_summary_16_ent",
    "qwen_summary_64",
    "qwen_summary_64_ent",
)


def main() -> None:
    set_mlx_limits(mx)
    out_dir = HERE / "out"
    qa_path = out_dir / "stage0_qa.jsonl"
    sum_path = out_dir / "stage0_val_summaries.jsonl"

    mt_val = load_handoff_mt(("val",))
    rq_val = load_real_qa(("val",))
    assert_val_only(mt_val)
    assert_val_only(rq_val)
    all_val = mt_val + rq_val

    sum_map = {r["id"]: r for r in load_jsonl(sum_path)}
    assert len(sum_map) >= len(all_val), f"Missing val summaries: {len(sum_map)} < {len(all_val)}"

    done_keys = {(r["id"], r["arm"]) for r in load_jsonl(qa_path)}
    print(f"[stage0_phi] VAL items={len(all_val)} (MT={len(mt_val)}, real_qa={len(rq_val)}), done_pairs={len(done_keys)}")

    with gpu_lock("stage0_phi") as lock_info:
        t_hold0 = lock_info["hold_start"]
        t0 = time.perf_counter()
        phi, p_tok = mlx_load(PHI_ID)
        print(f"[stage0_phi] Loaded {PHI_ID} in {time.perf_counter() - t0:.1f}s")
        check_mem(mx, "phi_loaded", log=True)

        buf = []
        hit_cap = False
        for arm in ARMS:
            t_arm = time.perf_counter()
            n_run = 0
            for r in all_val:
                if time.perf_counter() - t_hold0 >= 780:
                    hit_cap = True
                    break
                if (r["id"], arm) in done_keys:
                    continue
                sm = sum_map[r["id"]]
                stxt = sm["summary_16"] if "16" in arm else (sm["summary_64"] if "64" in arm else "")
                prompt, _ = make_eval_qa_prompt(r, arm, summary_text=stxt)
                raw_out, _tp, _td, _ng = phi_generate_greedy(phi, p_tok, prompt, soft_tokens=None, max_new_tokens=20)
                ent_toks = len(p_tok.encode(r["entities_str"], add_special_tokens=False))
                buf.append({
                    "id": r["id"],
                    "task": r["task"],
                    "split": r["split"],
                    "cluster": r["cluster"],
                    "qtype": r.get("qtype", ""),
                    "source": r.get("source", r.get("domain", "")),
                    "ans_in_entities": int(r["ans_in_entities"]),
                    "arm": arm,
                    "raw_output": raw_out,
                    "golds": r["golds"],
                    "correct": int(match(raw_out, r["golds"])),
                    "f1": round(squad_f1(raw_out, r["golds"]), 4),
                    "n_entities": int(r["n_entities"]),
                    "entity_tokens": int(ent_toks),
                })
                n_run += 1
                if len(buf) >= 100:
                    append_jsonl(qa_path, buf)
                    buf = []
            if buf:
                append_jsonl(qa_path, buf)
                buf = []
            mx.clear_cache()
            print(f"[stage0_phi] arm={arm:22s} ran={n_run} in {time.perf_counter()-t_arm:.1f}s", flush=True)
            if hit_cap:
                print("[stage0_phi] Hit 780s chunk cap; saving & releasing lock for resume.", flush=True)
                break
        check_mem(mx, "stage0_phi_end", log=True)
        del phi
        gc.collect()
        mx.clear_cache()

    if hit_cap:
        print("[stage0_phi] Partial chunk complete; re-run stage0_phi.py to finish remaining arms.")
        return

    # Compute exact G0-1 gate numbers
    rows = load_jsonl(qa_path)
    def _mean(task: str, arm: str, field: str, aie: int | None = None) -> float:
        sub = [x[field] for x in rows if x["task"] == task and x["arm"] == arm and (aie is None or x["ans_in_entities"] == aie)]
        return float(np.mean(sub)) if sub else 0.0

    table = {}
    for arm in ARMS:
        mt_acc = _mean("handoff_mt", arm, "correct")
        mt_f1 = _mean("handoff_mt", arm, "f1")
        rq_f1 = _mean("real_qa", arm, "f1")
        rq_f1_0 = _mean("real_qa", arm, "f1", aie=0)
        rq_f1_1 = _mean("real_qa", arm, "f1", aie=1)
        table[arm] = {
            "mt_acc": round(mt_acc, 4),
            "mt_f1": round(mt_f1, 4),
            "rq_f1_all": round(rq_f1, 4),
            "rq_f1_non_ent": round(rq_f1_0, 4),
            "rq_f1_ent": round(rq_f1_1, 4),
        }

    # Per-qtype breakdown on handoff_mt for full_text vs entities_only
    mt_qtype = {}
    for qt in ("binding_entity", "binding_amount", "final_decision", "policy_status"):
        ft = np.mean([x["correct"] for x in rows if x["task"] == "handoff_mt" and x["qtype"] == qt and x["arm"] == "full_text_base"])
        eo = np.mean([x["correct"] for x in rows if x["task"] == "handoff_mt" and x["qtype"] == qt and x["arm"] == "entities_only_base"])
        mt_qtype[qt] = {"full_text_base": round(float(ft), 4), "entities_only_base": round(float(eo), 4)}

    mt_full = table["full_text_base"]["mt_acc"]
    mt_ent = table["entities_only_base"]["mt_acc"]
    rq_gap_all = table["full_text_base"]["rq_f1_all"] - table["entities_only_base"]["rq_f1_all"]
    rq_gap_0 = table["full_text_base"]["rq_f1_non_ent"] - table["entities_only_base"]["rq_f1_non_ent"]

    g01 = {
        "mt_full_acc": round(mt_full, 4),
        "mt_entities_acc": round(mt_ent, 4),
        "mt_headroom": round(mt_full - mt_ent, 4),
        "rq_full_f1_all": table["full_text_base"]["rq_f1_all"],
        "rq_entities_f1_all": table["entities_only_base"]["rq_f1_all"],
        "rq_headroom_all": round(rq_gap_all, 4),
        "rq_full_f1_non_ent": table["full_text_base"]["rq_f1_non_ent"],
        "rq_entities_f1_non_ent": table["entities_only_base"]["rq_f1_non_ent"],
        "rq_headroom_non_ent": round(rq_gap_0, 4),
        "G0_1_MT_PASS": bool(mt_full >= 0.75 and (mt_full - mt_ent) >= 0.25),
        "G0_1_RQ_ALL_PASS": bool(rq_gap_all >= 0.15),
        "G0_1_RQ_NONENT_PASS": bool(rq_gap_0 >= 0.25),
    }
    g01["G0_1_PASS"] = bool(g01["G0_1_MT_PASS"] and g01["G0_1_RQ_ALL_PASS"] and g01["G0_1_RQ_NONENT_PASS"])

    g02 = json.loads((out_dir / "stage0_g02.json").read_text())
    g03 = json.loads((HERE / "splits.json").read_text())["cpu_tfidf_audit"]["mt_val_entities_only_tfidf"]["macro_auroc"]
    summary = {
        "stage0_table": table,
        "mt_qtype_breakdown": mt_qtype,
        "G0_1": g01,
        "G0_2": g02,
        "G0_3": {"mt_val_entities_only_tfidf": g03, "G0_3_PASS": bool(g03 <= 0.65)},
        "STAGE0_ALL_PASS": bool(g01["G0_1_PASS"] and g02["G0_2_PASS"] and (g03 <= 0.65)),
    }
    (out_dir / "stage0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== STAGE 0 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
