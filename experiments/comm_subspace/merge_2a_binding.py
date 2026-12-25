"""CPU-only merge script for Part 2A-ii verdict across modes (D3).

Applies SPEC.md verdict rules in exact order:
  1. UNINFORMATIVE         : phi_own_L10 asked < 0.80
  2. NO_COLLAPSE_TO_RESCUE : single_fact_full asked >= 0.50 (contrast only)
  3. SUBSPACE_RESCUE_PASS  : two_fact_low asked >= 0.50 AND gap_first 97.5% CI lo > 0
                             AND gap_second 97.5% CI lo > 0 AND (two_fact_low - two_fact_full) asked >= 0.05 with 97.5% CI lo > 0
  4. CORPUS_RESCUE_ONLY    : two_fact_full asked >= 0.50 AND gap_first 97.5% CI lo > 0 AND gap_second 97.5% CI lo > 0
  5. FAIL                  : otherwise
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as cm


def load_arm(path, arm, split="test_bind"):
    rows = [json.loads(l) for l in open(path)]
    sub = [r for r in rows if r["split"] == split and r["arm"] == arm]
    sub.sort(key=lambda r: r["item_id"])
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vc", choices=["unseen_values", "all_values"], default="unseen_values")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    base = HERE / ("results_2a_binding_smoke" if args.smoke else "results_2a_binding")
    p_ceil = base / f"{args.vc}_ceilings/raw.jsonl"
    if not p_ceil.exists() and (base / "unseen_values_ceilings/raw.jsonl").exists():
        p_ceil = base / "unseen_values_ceilings/raw.jsonl"
    p_s = base / f"{args.vc}_single_fact/raw.jsonl"
    p_t = base / f"{args.vc}_two_fact/raw.jsonl"
    p_r = base / f"{args.vc}_refs/raw.jsonl"

    phi_own = load_arm(p_ceil, "phi_own_L10")
    en = load_arm(p_ceil, "english")
    c1 = load_arm(p_s, "single_fact_full")
    c2 = load_arm(p_s, "single_fact_low")
    c3 = load_arm(p_t, "two_fact_full")
    c4 = load_arm(p_t, "two_fact_low")

    assert len(phi_own) == len(c1) == len(c2) == len(c3) == len(c4) > 0
    ids = [r["item_id"] for r in c1]
    assert all([r["item_id"] for r in arr] == ids for arr in (phi_own, en, c2, c3, c4))

    cl = np.array([r["cluster_id"] for r in c1])
    fst = np.array([r["asked_first"] for r in c1], dtype=bool)
    yr = np.array([r["is_year"] for r in c1], dtype=bool)

    def stats(rows):
        ha = np.array([r["hit_asked"] for r in rows], dtype=float)
        hb = np.array([r["hit_other"] for r in rows], dtype=float)
        gap = ha - hb
        return ha, hb, dict(
            asked=cm.boot_ci(ha, cl, ci=0.975),
            other=cm.boot_ci(hb, cl, ci=0.975),
            gap=cm.boot_ci(gap, cl, ci=0.975),
            gap_first=cm.boot_ci(gap[fst], cl[fst], ci=0.975),
            gap_second=cm.boot_ci(gap[~fst], cl[~fst], ci=0.975),
            asked_years=cm.boot_ci(ha[yr], cl[yr], ci=0.95),
            asked_words=cm.boot_ci(ha[~yr], cl[~yr], ci=0.95),
            gap_years=cm.boot_ci(gap[yr], cl[yr], ci=0.95),
            gap_words=cm.boot_ci(gap[~yr], cl[~yr], ci=0.95),
        )

    _, _, st_own = stats(phi_own)
    _, _, st_en = stats(en)
    ha1, _, st1 = stats(c1)
    ha2, _, st2 = stats(c2)
    ha3, _, st3 = stats(c3)
    ha4, _, st4 = stats(c4)

    sub_diff = cm.boot_ci(ha4 - ha3, cl, ci=0.975)
    corp_diff = cm.boot_ci(ha3 - ha1, cl, ci=0.975)
    interaction = cm.boot_ci((ha4 - ha3) - (ha2 - ha1), cl, ci=0.975)

    both4 = st4["gap_first"][1] > 0.0 and st4["gap_second"][1] > 0.0
    both3 = st3["gap_first"][1] > 0.0 and st3["gap_second"][1] > 0.0

    # Strict SPEC verdict order (D3, C10)
    if st_own["asked"][0] < 0.80:
        verdict = "UNINFORMATIVE"
    elif st1["asked"][0] >= 0.50:
        verdict = "NO_COLLAPSE_TO_RESCUE"
    elif st4["asked"][0] >= 0.50 and both4 and sub_diff[0] >= 0.05 and sub_diff[1] > 0.0:
        verdict = "SUBSPACE_RESCUE_PASS"
    elif st3["asked"][0] >= 0.50 and both3:
        verdict = "CORPUS_RESCUE_ONLY"
    else:
        verdict = "FAIL"

    refs = {}
    if p_r.exists():
        for arm in ("ref_L7_to_L6_two_rs0.1", "ref_L0_to_L0_two_rs0.1", "ref_L7_to_L6_single_rs0.1"):
            ra = load_arm(p_r, arm)
            if ra:
                refs[arm] = stats(ra)[2]

    out = dict(
        value_cond=args.vc,
        smoke=bool(args.smoke),
        n_test=len(ids),
        verdict=verdict,
        ceilings=dict(english=st_en, phi_own_L10=st_own),
        cells=dict(single_fact_full=st1, single_fact_low=st2, two_fact_full=st3, two_fact_low=st4),
        contrasts_975=dict(
            two_low_minus_two_full_asked=sub_diff,
            two_full_minus_single_full_asked=corp_diff,
            interaction_asked=interaction,
        ),
        refs=refs,
    )
    out_path = base / f"merged_{args.vc}.json"
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"[{args.vc}] verdict={verdict} n={len(ids)} | own10={st_own['asked'][0]:.3f} c1={st1['asked'][0]:.3f} c2={st2['asked'][0]:.3f} c3={st3['asked'][0]:.3f} c4={st4['asked'][0]:.3f} | c4-c3={sub_diff}")


if __name__ == "__main__":
    main()
