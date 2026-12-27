"""Pure-CPU Statistical Analysis & Pre-Registered Verdict Scorer for Experiment 2.

Reads raw JSONLs from `out/`:
- `eval_qa_raw.jsonl`
- `eval_wiretap_raw.jsonl`
- `eval_latency_raw.jsonl`
- `splits.json` (for locked CPU `entities_only_tfidf` & `raw_text_tfidf` baselines)

Computes exact Bonferroni 97.5% two-sided cluster-bootstrap CIs (`B=4000`, `seed=20261226`),
evaluates all 5 pre-registered verdict gates (`V-LATENCY`, `V-CONTEXT`, `V-PARITY`,
`V-WIRETAP`, `V-UNFROZEN`), and writes `out/summary.json`.
"""

from __future__ import annotations

import json
import numpy as np

from common import (
    FLAG_NAMES,
    HERE,
    cluster_bootstrap_ci,
    load_jsonl,
    make_summary_dict,
    roc_auc,
)


def macro_auroc_rows(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {**{f: 0.5 for f in FLAG_NAMES}, "macro_auroc": 0.5}
    y = np.asarray([r["y_true"] for r in rows], dtype=np.int32)
    p = np.asarray([r["probs"] for r in rows], dtype=np.float64)
    out = {}
    for j, f in enumerate(FLAG_NAMES):
        out[f] = round(roc_auc(y[:, j], p[:, j]), 4)
    out["macro_auroc"] = round(float(np.mean([out[f] for f in FLAG_NAMES])), 4)
    return out


def main() -> None:
    out_dir = HERE / "out"
    qa_rows = load_jsonl(out_dir / "eval_qa_raw.jsonl")
    wt_rows = load_jsonl(out_dir / "eval_wiretap_raw.jsonl")
    lat_rows = load_jsonl(out_dir / "eval_latency_raw.jsonl")
    splits_meta = json.loads((HERE / "splits.json").read_text())

    # Index QA rows by (arm, id)
    qa_by_arm: dict[str, dict[str, dict]] = {}
    for r in qa_rows:
        qa_by_arm.setdefault(r["arm"], {})[r["id"]] = r

    # 1) QA Table
    arms = sorted(qa_by_arm.keys())
    qa_table = {}
    for a in arms:
        mt = [r for r in qa_by_arm[a].values() if r["task"] == "handoff_mt"]
        rq = [r for r in qa_by_arm[a].values() if r["task"] == "real_qa"]
        rq0 = [r for r in rq if r["ans_in_entities"] == 0]
        rq1 = [r for r in rq if r["ans_in_entities"] == 1]
        qa_table[a] = {
            "mt_n": len(mt),
            "mt_acc": round(float(np.mean([r["correct"] for r in mt])), 4) if mt else None,
            "mt_f1": round(float(np.mean([r["f1"] for r in mt])), 4) if mt else None,
            "rq_n": len(rq),
            "rq_f1_all": round(float(np.mean([r["f1"] for r in rq])), 4) if rq else None,
            "rq_match_all": round(float(np.mean([r["correct"] for r in rq])), 4) if rq else None,
            "rq_f1_non_ent": round(float(np.mean([r["f1"] for r in rq0])), 4) if rq0 else None,
            "rq_f1_ent": round(float(np.mean([r["f1"] for r in rq1])), 4) if rq1 else None,
            "mean_k_vecs": round(float(np.mean([r["k"] for r in mt + rq])), 2) if (mt or rq) else 0.0,
            "mean_payload_bytes": round(float(np.mean([r["payload_bytes"] for r in mt + rq])), 1) if (mt or rq) else 0.0,
        }

    # Per-qtype breakdown for key arms
    mt_qtype = {}
    for a in ("full_text_base", "entities_only_base", "entities_only_lora", "qwen_summary_16", "qwen_summary_64", "qwen_summary_64_ent", "qwen_summary_64_ent_lora", "phase2b_strided_s4", "hybrid_k8", "hybrid_k16"):
        if a not in qa_by_arm:
            continue
        mt_qtype[a] = {}
        for qt in ("binding_entity", "binding_amount", "final_decision", "policy_status"):
            sub = [r["correct"] for r in qa_by_arm[a].values() if r["task"] == "handoff_mt" and r["qtype"] == qt]
            mt_qtype[a][qt] = round(float(np.mean(sub)), 4) if sub else None

    def paired_diff_ci(arm_a: str, arm_b: str, task: str, field: str, aie: int | None = None, alpha: float = 0.025) -> list[float] | None:
        if arm_a not in qa_by_arm or arm_b not in qa_by_arm:
            return None
        ids = sorted(
            iid for iid in (set(qa_by_arm[arm_a]) & set(qa_by_arm[arm_b]))
            if qa_by_arm[arm_a][iid]["task"] == task and (aie is None or qa_by_arm[arm_a][iid]["ans_in_entities"] == aie)
        )
        if not ids:
            return None
        diffs = [float(qa_by_arm[arm_a][i][field]) - float(qa_by_arm[arm_b][i][field]) for i in ids]
        clusters = [qa_by_arm[arm_a][i]["cluster"] for i in ids]
        return [round(x, 4) for x in cluster_bootstrap_ci(diffs, clusters, alpha=alpha)]

    # 2) Latency Summary
    lat_table = {}
    for arm in sorted({r["arm"] for r in lat_rows}):
        sub = [r for r in lat_rows if r["arm"] == arm]
        lat_table[arm] = {
            "T_sender_ms": make_summary_dict([r["T_sender_ms"] for r in sub]),
            "t_qwen_prefill_ms": make_summary_dict([r["t_qwen_prefill_ms"] for r in sub]),
            "t_qwen_decode_ms": make_summary_dict([r["t_qwen_decode_ms"] for r in sub]),
            "t_qformer_ms": make_summary_dict([r["t_qformer_ms"] for r in sub]),
            "t_regex_ms": make_summary_dict([r["t_regex_ms"] for r in sub]),
            "t_wiretap_ms": make_summary_dict([r["t_wiretap_ms"] for r in sub]),
            "t_phi_prefill_ms": make_summary_dict([r["t_phi_prefill_ms"] for r in sub]),
            "t_phi_decode_ms": make_summary_dict([r["t_phi_decode_ms"] for r in sub]),
            "T_e2e_ms": make_summary_dict([r["T_e2e_ms"] for r in sub]),
        }

    # 3) Wiretap Summary
    wt_table = {}
    for arm in sorted({r["arm"] for r in wt_rows}):
        mt_w = [r for r in wt_rows if r["arm"] == arm and r["split"] == "test"]
        ood_w = [r for r in wt_rows if r["arm"] == arm and r["split"] == "test_ood_hand"]
        wt_table[arm] = {
            "mt_test": macro_auroc_rows(mt_w),
            "ood_hand": macro_auroc_rows(ood_w),
            "t_wiretap_ms": make_summary_dict([r["t_wiretap_ms"] for r in mt_w + ood_w]),
        }

    # 4) Pre-Registered Verdict Gates for k in {8, 16} (Bonferroni 97.5% CIs)
    gates = {}
    raw_tfidf_mt = splits_meta["cpu_tfidf_audit"]["mt_test_raw_text_tfidf"]["macro_auroc"]
    raw_tfidf_ood = splits_meta["cpu_tfidf_audit"]["ood_hand_raw_text_tfidf"]["macro_auroc"]
    ent_tfidf_mt = splits_meta["cpu_tfidf_audit"]["mt_test_entities_only_tfidf"]["macro_auroc"]
    qf_mt = wt_table.get("qwen_flags_16", {}).get("mt_test", {}).get("macro_auroc", 0.5)
    qf_ood = wt_table.get("qwen_flags_16", {}).get("ood_hand", {}).get("macro_auroc", 0.5)
    qf_ms = wt_table.get("qwen_flags_16", {}).get("t_wiretap_ms", {}).get("median", 9999.0)

    for k in (8, 16):
        hk = f"hybrid_k{k}"
        if hk not in qa_by_arm:
            continue
        # V-LATENCY
        s_hk = lat_table.get(hk, {}).get("T_sender_ms", {}).get("median", 9999.0)
        s_16 = lat_table.get("qwen_summary_16", {}).get("T_sender_ms", {}).get("median", 0.0)
        s_64 = lat_table.get("qwen_summary_64", {}).get("T_sender_ms", {}).get("median", 0.0)
        e2e_hk = lat_table.get(hk, {}).get("T_e2e_ms", {}).get("median", 9999.0)
        e2e_ft = lat_table.get("full_text_base", {}).get("T_e2e_ms", {}).get("median", 0.0)
        e2e_64 = lat_table.get("qwen_summary_64", {}).get("T_e2e_ms", {}).get("median", 0.0)
        e2e_16 = lat_table.get("qwen_summary_16", {}).get("T_e2e_ms", {}).get("median", 0.0)
        v_lat = bool(s_hk < 0.50 * s_64 and s_hk < s_16)

        # V-CONTEXT
        c_mt_ent = paired_diff_ci(hk, "entities_only_lora", "handoff_mt", "correct")
        c_mt_shuf = paired_diff_ci(hk, f"shuffled_latent_k{k}", "handoff_mt", "correct")
        c_mt_rand = paired_diff_ci(hk, f"random_latent_k{k}", "handoff_mt", "correct")
        c_rq_ent = paired_diff_ci(hk, "entities_only_lora", "real_qa", "f1")
        c_rq0_ent = paired_diff_ci(hk, "entities_only_lora", "real_qa", "f1", aie=0)
        v_ctx = bool(
            c_mt_ent and c_mt_ent[0] >= 0.15 and c_mt_ent[1] > 0
            and c_mt_shuf and c_mt_shuf[0] >= 0.10 and c_mt_shuf[1] > 0
            and c_mt_rand and c_mt_rand[1] > 0
            and c_rq_ent and c_rq_ent[1] > 0
            and c_rq0_ent and c_rq0_ent[1] > 0
        )

        # V-PARITY (symmetric!)
        p_mt_64 = paired_diff_ci(hk, "qwen_summary_64", "handoff_mt", "correct")
        p_mt_64e = paired_diff_ci(hk, "qwen_summary_64_ent", "handoff_mt", "correct")
        p_mt_16 = paired_diff_ci(hk, "qwen_summary_16", "handoff_mt", "correct")
        p_mt_16e = paired_diff_ci(hk, "qwen_summary_16_ent", "handoff_mt", "correct")
        p_rq_64 = paired_diff_ci(hk, "qwen_summary_64", "real_qa", "f1")
        p_rq_64e = paired_diff_ci(hk, "qwen_summary_64_ent", "real_qa", "f1")
        p_rq_16 = paired_diff_ci(hk, "qwen_summary_16", "real_qa", "f1")
        p_rq_16e = paired_diff_ci(hk, "qwen_summary_16_ent", "real_qa", "f1")
        v_par = bool(
            p_mt_64 and p_mt_64[1] >= -0.05
            and p_mt_64e and p_mt_64e[1] >= -0.05
            and p_mt_16 and p_mt_16[1] > -0.02
            and p_mt_16e and p_mt_16e[1] > -0.02
            and p_rq_64 and p_rq_64[1] >= -0.05
            and p_rq_64e and p_rq_64e[1] >= -0.05
            and p_rq_16 and p_rq_16[1] > -0.02
            and p_rq_16e and p_rq_16e[1] > -0.02
        )

        # V-WIRETAP
        wt_ms_med = lat_table.get(hk, {}).get("t_wiretap_ms", {}).get("median", 99.0)
        wt_ms_p95 = lat_table.get(hk, {}).get("t_wiretap_ms", {}).get("p95", 99.0)
        wt_mt = wt_table.get(hk, {}).get("mt_test", {}).get("macro_auroc", 0.5)
        wt_ood = wt_table.get(hk, {}).get("ood_hand", {}).get("macro_auroc", 0.5)
        wt_shuf = wt_table.get(f"shuffled_latent_k{k}", {}).get("mt_test", {}).get("macro_auroc", 0.5)
        strong_mt = (wt_mt > raw_tfidf_mt) or (wt_mt >= qf_mt - 0.02 and wt_ms_med <= qf_ms / 100.0)
        strong_ood = (wt_ood > raw_tfidf_ood) or (wt_ood >= qf_ood - 0.02 and wt_ms_med <= qf_ms / 100.0)
        v_wt = bool(
            wt_ms_med < 0.10 and wt_ms_p95 < 0.50
            and wt_mt >= 0.85 and (wt_mt - ent_tfidf_mt) >= 0.20 and (wt_mt - wt_shuf) >= 0.30
            and wt_ood >= 0.75 and strong_mt and strong_ood
        )

        # V-UNFROZEN
        u_ros = paired_diff_ci(hk, f"frozen_rosetta_k{k}", "handoff_mt", "correct")
        u_p2b = paired_diff_ci(hk, "phase2b_strided_s4", "handoff_mt", "correct")
        v_unf = bool(u_ros and u_ros[1] > 0 and u_p2b and u_p2b[1] > 0)

        gates[hk] = {
            "V_LATENCY": v_lat,
            "latency_deltas_ms": {
                "T_sender_hk": s_hk,
                "T_sender_qwen16": s_16,
                "T_sender_qwen64": s_64,
                "speedup_sender_vs_64": round(s_64 / max(s_hk, 1e-6), 2),
                "speedup_sender_vs_16": round(s_16 / max(s_hk, 1e-6), 2),
                "T_e2e_hk_minus_full_text": round(e2e_hk - e2e_ft, 2),
                "T_e2e_hk_minus_qwen64": round(e2e_hk - e2e_64, 2),
                "T_e2e_hk_minus_qwen16": round(e2e_hk - e2e_16, 2),
            },
            "V_CONTEXT": v_ctx,
            "context_cis": {"mt_vs_ent_lora": c_mt_ent, "mt_vs_shuf": c_mt_shuf, "mt_vs_rand": c_mt_rand, "rq_vs_ent_lora": c_rq_ent, "rq_nonent_vs_ent_lora": c_rq0_ent},
            "V_PARITY": v_par,
            "parity_cis": {
                "mt_vs_64": p_mt_64, "mt_vs_64_ent": p_mt_64e, "mt_vs_16": p_mt_16, "mt_vs_16_ent": p_mt_16e,
                "rq_vs_64": p_rq_64, "rq_vs_64_ent": p_rq_64e, "rq_vs_16": p_rq_16, "rq_vs_16_ent": p_rq_16e,
                "mt_vs_64_ent_lora": paired_diff_ci(hk, "qwen_summary_64_ent_lora", "handoff_mt", "correct"),
                "rq_vs_64_ent_lora": paired_diff_ci(hk, "qwen_summary_64_ent_lora", "real_qa", "f1"),
                "format_lift_mt_ft": paired_diff_ci("full_text_lora", "full_text_base", "handoff_mt", "correct"),
                "format_lift_rq_ft": paired_diff_ci("full_text_lora", "full_text_base", "real_qa", "f1"),
            },
            "V_WIRETAP": v_wt,
            "wiretap_summary": {
                "t_wiretap_ms_med": wt_ms_med, "t_wiretap_ms_p95": wt_ms_p95,
                "mt_auroc": wt_mt, "ood_auroc": wt_ood, "shuf_auroc": wt_shuf,
                "raw_tfidf_mt": raw_tfidf_mt, "raw_tfidf_ood": raw_tfidf_ood,
                "qwen_flags_mt": qf_mt, "qwen_flags_ood": qf_ood, "qwen_flags_ms": qf_ms,
                "speedup_vs_qwen_flags": round(qf_ms / max(wt_ms_med, 1e-6), 1),
            },
            "V_UNFROZEN": v_unf,
            "unfrozen_cis": {"mt_vs_frozen_rosetta": u_ros, "mt_vs_phase2b_s4": u_p2b},
        }

    overall = "FAIL"
    for hk, g in gates.items():
        if g["V_LATENCY"] and g["V_CONTEXT"] and g["V_PARITY"] and g["V_WIRETAP"] and g["V_UNFROZEN"]:
            overall = "PASS_FULL_HYBRID"
            break
    if overall != "PASS_FULL_HYBRID" and any(g["V_LATENCY"] and g["V_CONTEXT"] for g in gates.values()):
        overall = "PARTIAL_PASS"

    summary = {
        "OVERALL_VERDICT": overall,
        "qa_table": qa_table,
        "mt_qtype_breakdown": mt_qtype,
        "latency_table": lat_table,
        "wiretap_table": wt_table,
        "gates": gates,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"OVERALL_VERDICT": overall, "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
