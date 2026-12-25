"""Analysis & verdict generator (CPU ONLY) for Thread 4 (pred_residual).

Usage:
  .venv/bin/python experiments/pred_residual/analyse.py [--smoke]
Implements every pre-registered rule in SPEC.md Rev 2 (V1, V2, V3, B3, B4, C5, C7, C9, T4).
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def load_arm_scores(rows, medium, selector, budget, subset_type=None):
    by_id = collections.defaultdict(list)
    clusters = {}
    ais_by_id = collections.defaultdict(list)
    cost = collections.defaultdict(list)
    for r in rows:
        if r["medium"] != medium or r["selector"] != selector or r["budget"] != budget:
            continue
        if subset_type and r["type"] != subset_type:
            continue
        by_id[r["id"]].append(r["correct"])
        ais_by_id[r["id"]].append(r["answer_in_selection"])
        clusters[r["id"]] = r["cluster"]
        cost["payload_count"].append(r["payload_count"])
        cost["gap_tokens"].append(r["gap_tokens"])
        cost["separator_tokens"].append(r["separator_tokens"])
        cost["mask_bits_comb"].append(r["mask_bits_comb"])
        cost["payload_bits_raw"].append(r["payload_bits_raw"])
        cost["N_phi"].append(r["N_phi"])
        cost["n_real_passage_ids"].append(r["n_real_passage_ids"])
        if r["exact_offset_matches"] is not None:
            cost["exact_offset_frac"].append(r["exact_offset_matches"] / max(r["k"], 1))
        if r["was_truncated"] is not None:
            cost["was_truncated"].append(r["was_truncated"])
            cost["uncut_phi_tokens"].append(r["uncut_phi_tokens"])
    ids = sorted(by_id.keys())
    if not ids:
        return None
    acc = np.array([np.mean(by_id[i]) for i in ids], dtype=np.float64)
    ais = np.array([np.mean(ais_by_id[i]) for i in ids], dtype=np.float64)
    cl = [clusters[i] for i in ids]
    return {
        "ids": ids,
        "clusters": cl,
        "acc": acc,
        "ais": ais,
        "n": len(ids),
        "cost": {k: float(np.mean(v)) for k, v in cost.items()},
    }


def fmt_ci(ci_pts):
    return f"{ci_pts[0]:.1f}% [{ci_pts[1]:.1f}, {ci_pts[2]:.1f}]"


def pct_ci(arr, clusters):
    return [100.0 * x for x in C.cluster_bootstrap_ci(arr, clusters)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-subdir", default=None)
    args = ap.parse_args()

    out_dir, _ = C.resolve_out_dirs(args.smoke, args.out_subdir)
    g0 = json.load(open(out_dir / "stage0_gates.json"))
    g2_path = out_dir / "stage2_gates.json"
    if not g2_path.exists():
        print(f"Stopped at Stage 0: {g0['NEXT_ACTION']}", flush=True)
        return
    g3 = json.load(open(g2_path))
    chosen_text = g3["chosen_text"]
    alt_text = "text_compact" if chosen_text == "text_with_gaps" else "text_with_gaps"
    latent_ran = bool(g3["run_latent_on_test"])

    val_rows = [json.loads(l) for l in open(out_dir / "raw_stage2_val.jsonl")]
    test_rows = [json.loads(l) for l in open(out_dir / "raw_stage2_test.jsonl")]
    surp_test = [json.loads(l) for l in open(out_dir / "surprisals_test.jsonl")]

    # Jaccard overlap between phi_surprisal and qwen_surprisal (C9).
    jacc = {}
    for bud in C.BUDGETS:
        vals = []
        for sm in surp_test:
            N = sm["N_phi"]
            k = int(bud * N)
            sp = C.select_indices("phi_surprisal", k, N, s_phi=sm["s_phi"])
            sq = C.select_indices("qwen_surprisal", k, N, s_qwen=sm["s_qwen_on_phi"])
            vals.append(C.jaccard(sp, sq))
        jacc[str(bud)] = round(float(np.mean(vals)), 4)

    # Pick best English arm on VAL at b=0.30 (B3, R4: both formats for all 5 deterministic selectors + summary).
    val_eng_candidates = []
    for med, sel in (
        [(chosen_text, s) for s in C.DETERMINISTIC_SELECTORS]
        + [(alt_text, s) for s in C.DETERMINISTIC_SELECTORS]
        + [(chosen_text, "random"), (chosen_text, "random_span"), ("qwen_summary", "summary")]
    ):
        d = load_arm_scores(val_rows, med, sel, C.PRIMARY_BUDGET)
        if d is not None:
            val_eng_candidates.append((float(d["acc"].mean()), med, sel))
    val_eng_candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    best_eng_val = val_eng_candidates[0]
    best_eng_med, best_eng_sel = best_eng_val[1], best_eng_val[2]

    best_cheap_text_val = max(
        ((float(load_arm_scores(val_rows, chosen_text, s, C.PRIMARY_BUDGET)["acc"].mean()), s) for s in C.CHEAP_SELECTORS),
        key=lambda x: (x[0], x[1]),
    )[1]

    # Collect test arms.
    fe = load_arm_scores(test_rows, "anchor", "none", 1.0)
    cl = fe["clusters"]
    np_ = load_arm_scores(test_rows, "anchor", "none", 0.0)
    ti = load_arm_scores(test_rows, "anchor_title_only", "none", 0.0)
    fl = load_arm_scores(test_rows, "full_latent_L7_L6", "none", 1.0) if latent_ran else None

    def eval_worth_it(med, bud=C.PRIMARY_BUDGET):
        arm = load_arm_scores(test_rows, med, "phi_surprisal", bud)
        rnd = load_arm_scores(test_rows, med, "random", bud)
        spn = load_arm_scores(test_rows, med, "random_span", bud)
        qwn = load_arm_scores(test_rows, med, "qwen_surprisal", bud)
        assert arm["ids"] == fe["ids"] == rnd["ids"] == spn["ids"] == qwn["ids"]
        d_fe = pct_ci(arm["acc"] - fe["acc"], cl)
        d_rnd = pct_ci(arm["acc"] - rnd["acc"], cl)
        d_spn = pct_ci(arm["acc"] - spn["acc"], cl)
        d_qwn = pct_ci(arm["acc"] - qwn["acc"], cl)
        passed = bool(d_fe[1] > -5.0 and d_rnd[1] > 0.0 and d_spn[1] > 0.0 and d_qwn[1] > 0.0)
        cheap_diffs = {}
        for cs in C.CHEAP_SELECTORS:
            cd = load_arm_scores(test_rows, med, cs, bud)
            cheap_diffs[cs] = pct_ci(arm["acc"] - cd["acc"], cl)
        # B4: check if beats best cheap selector with CI low > 0 (check against all three cheap rules on test too)
        beats_all_cheap = all(v[1] > 0.0 for v in cheap_diffs.values())
        headline = ("PASS" if (passed and beats_all_cheap) else
                    ("PASS — surprisal adds nothing over a cheap rule" if passed else "FAIL"))
        return {
            "medium": med,
            "acc": pct_ci(arm["acc"], cl),
            "minus_full_english": d_fe,
            "minus_random": d_rnd,
            "minus_random_span": d_spn,
            "minus_qwen_surprisal": d_qwn,
            "minus_cheap": cheap_diffs,
            "beats_all_cheap": beats_all_cheap,
            "WORTH_IT": passed,
            "headline": headline,
            "answer_in_selection_rate": round(100.0 * float(arm["ais"].mean()), 2),
        }

    v2_text = eval_worth_it(chosen_text)
    v1_latent = eval_worth_it("sparse_states_L7_L6") if latent_ran else None

    # V3: LATENT_VS_TEXT (B3: best English arm picked on val, plus same-position mechanism contrast).
    best_eng_test = load_arm_scores(test_rows, best_eng_med, best_eng_sel, C.PRIMARY_BUDGET)
    text_phi_test = load_arm_scores(test_rows, chosen_text, "phi_surprisal", C.PRIMARY_BUDGET)
    v3 = None
    if latent_ran:
        lat_phi = load_arm_scores(test_rows, "sparse_states_L7_L6", "phi_surprisal", C.PRIMARY_BUDGET)
        vs_best = pct_ci(lat_phi["acc"] - best_eng_test["acc"], cl)
        vs_same_pos = pct_ci(lat_phi["acc"] - text_phi_test["acc"], cl)
        verdict_v3 = (
            "LATENT_WINS" if vs_best[1] > 0.0 else
            ("TEXT_WINS" if vs_best[2] < 0.0 else "TIE (no difference detected, not equivalence)")
        )
        v3 = {
            "best_english_picked_on_val": f"{best_eng_med}/{best_eng_sel}",
            "best_english_val_acc": round(100.0 * best_eng_val[0], 2),
            "best_english_test_acc": pct_ci(best_eng_test["acc"], cl),
            "latent_minus_best_english": vs_best,
            "verdict": verdict_v3,
            "latent_minus_same_positions_text": vs_same_pos,
        }

    # Build full table (b=0.30 primary + descriptive b=0.10, 0.20) and cost ledger.
    table_primary = {}
    cost_ledger = {}
    media_list = ([("sparse_states_L7_L6", s) for s in (*C.DETERMINISTIC_SELECTORS, "random", "random_span")] if latent_ran else [])
    media_list += [(chosen_text, s) for s in (*C.DETERMINISTIC_SELECTORS, "random", "random_span")]
    media_list += [(alt_text, "phi_surprisal"), ("qwen_summary", "summary")]
    if (best_eng_med, best_eng_sel) not in media_list:
        media_list.append((best_eng_med, best_eng_sel))
    for med, sel in media_list:
        d = load_arm_scores(test_rows, med, sel, C.PRIMARY_BUDGET)
        if d is None:
            continue
        key = f"{med}/{sel}@0.30"
        ais_mask = d["ais"] >= 0.5
        acc_in = round(100.0 * float(d["acc"][ais_mask].mean()), 2) if ais_mask.any() else None
        acc_out = round(100.0 * float(d["acc"][~ais_mask].mean()), 2) if (~ais_mask).any() else None
        table_primary[key] = {
            "acc": pct_ci(d["acc"], cl),
            "minus_fe": pct_ci(d["acc"] - fe["acc"], cl),
            "ais_pct": round(100.0 * float(d["ais"].mean()), 2),
            "acc_when_ais_1": acc_in,
            "acc_when_ais_0": acc_out,
        }
        cost_ledger[key] = d["cost"]

    secondary_budgets = {}
    for bud in (0.10, 0.20):
        secondary_budgets[str(bud)] = {}
        sec_arms = ([("sparse_states_L7_L6", s) for s in ("phi_surprisal", "qwen_surprisal", "random")] if latent_ran else [])
        sec_arms += [(chosen_text, s) for s in ("phi_surprisal", "qwen_surprisal", "random")]
        sec_arms += [("qwen_summary", "summary")]
        for med, sel in sec_arms:
            d = load_arm_scores(test_rows, med, sel, bud)
            if d is not None:
                secondary_budgets[str(bud)][f"{med}/{sel}"] = {
                    "acc": pct_ci(d["acc"], cl),
                    "ais_pct": round(100.0 * float(d["ais"].mean()), 2),
                }
                cost_ledger[f"{med}/{sel}@{bud:.2f}"] = d["cost"]

    # Subgroup split: bridge vs comparison (C7).
    subgroups = {}
    for tname in ("bridge", "comparison"):
        fe_s = load_arm_scores(test_rows, "anchor", "none", 1.0, subset_type=tname)
        subgroups[tname] = {"n": fe_s["n"], "full_english": pct_ci(fe_s["acc"], fe_s["clusters"])}
        for med, sel in (
            ([("sparse_states_L7_L6", "phi_surprisal")] if latent_ran else [])
            + [(chosen_text, "phi_surprisal"), (chosen_text, "first_k"), ("qwen_summary", "summary")]
        ):
            ds = load_arm_scores(test_rows, med, sel, C.PRIMARY_BUDGET, subset_type=tname)
            subgroups[tname][f"{med}/{sel}@0.30"] = pct_ci(ds["acc"], ds["clusters"])

    # R3: verify answer_in_selection >= 99% at full selection on test too.
    ais_full_test = float(fe["ais"].mean())
    assert ais_full_test >= 0.99, f"R3 answer_in_selection full rate on test too low: {ais_full_test:.3f}"

    # Hard B1 audit across all state rows.
    state_leak = sum(
        1 for r in test_rows + val_rows
        if r["medium"] in ("sparse_states_L7_L6", "phi_own_L6", "full_latent_L7_L6") and r["n_real_passage_ids"] != 0
    )
    assert state_leak == 0, f"B1 AUDIT FAIL: {state_leak} state rows had real passage IDs!"

    # R2: summary diagnostics on test.
    sum_rows_test = [json.loads(l) for l in open(out_dir / "summaries_test.jsonl")]
    sum_empty_rate = float(np.mean([s["kept_phi_tokens"] == 0 for s in sum_rows_test]))
    sum_med_kept_over_k = float(np.median([s["kept_phi_tokens"] / max(s["k"], 1) for s in sum_rows_test]))

    results = {
        "smoke": args.smoke,
        "stage0_gates": g0,
        "stage2_gates": g3,
        "jaccard_phi_vs_qwen": jacc,
        "anchors_test": {
            "full_english": pct_ci(fe["acc"], cl),
            "no_passage": pct_ci(np_["acc"], cl),
            "title_only": pct_ci(ti["acc"], cl),
            "full_latent_L7_L6": pct_ci(fl["acc"], cl) if fl else None,
        },
        "V1_LATENT_WORTH_IT": v1_latent,
        "V2_TEXT_WORTH_IT": v2_text,
        "V3_LATENT_VS_TEXT": v3,
        "val_english_menu_0.30": [{"acc": round(100 * a, 2), "medium": m, "selector": s} for a, m, s in val_eng_candidates],
        "table_primary_0.30": table_primary,
        "secondary_budgets_descriptive": secondary_budgets,
        "subgroups_bridge_vs_comparison": subgroups,
        "b1_nonzero_real_passage_ids": state_leak,
        "ais_full_english_test_pct": round(100.0 * ais_full_test, 2),
        "summary_empty_rate_test": round(sum_empty_rate, 4),
        "summary_median_kept_over_k_test": round(sum_med_kept_over_k, 4),
        "best_cheap_text_val": best_cheap_text_val,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / "cost_ledger.json", "w") as f:
        json.dump(cost_ledger, f, indent=2)

    lines = [
        f"# Thread 4 (`pred_residual`) Summary{' (SMOKE - train only)' if args.smoke else ''}",
        "",
        f"- **Stage 0:** G1=`{g0['G1_PASS']}`, G2=`{g0['G2_PASS']}`, B7 text=`{g0['B7_TEXT_CONTINUE']}`, chosen_text=`{chosen_text}`, next=`{g0['NEXT_ACTION']}`",
        f"- **Stage 2 G3:** pass=`{g3['G3_PASS']}`, val `full_latent_L7_L6`={g3['val_full_latent_L7_L6']}% vs `full_english`={g3['val_full_english']}%",
        f"- **Test anchors (`n={fe['n']}`):** `full_english` {fmt_ci(results['anchors_test']['full_english'])}, `no_passage` {fmt_ci(results['anchors_test']['no_passage'])}, `title_only` {fmt_ci(results['anchors_test']['title_only'])}"
        + (f", `full_latent_L7_L6` {fmt_ci(results['anchors_test']['full_latent_L7_L6'])}" if fl else ""),
        f"- **V1 (`LATENT_WORTH_IT`, b=0.30):** {v1_latent['headline'] if v1_latent else 'NOT RUN (G2/G3 failed)'}",
        f"- **V2 (`TEXT_WORTH_IT`, b=0.30):** {v2_text['headline']} ({fmt_ci(v2_text['acc'])}, vs FE {fmt_ci(v2_text['minus_full_english'])})",
        f"- **V3 (`LATENT_VS_TEXT`, b=0.30):** {v3['verdict'] if v3 else 'NOT RUN'}",
        f"- **Jaccard(`phi_surprisal`, `qwen_surprisal`):** {jacc}",
        f"- **B1 state-arm real passage IDs (must be 0):** {state_leak}",
    ]
    with open(out_dir / "SUMMARY.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
