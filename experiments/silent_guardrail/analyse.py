"""CPU-only analysis for Experiment 1 (silent_guardrail).

Computes all pre-registered baselines, probes, Amendment 1 co-metrics, cross-regime LORO,
within-regime cross-domain/topic OOD, per-generator R3 breakdowns, latency Pareto table,
and 4,000 stratified cluster-paired bootstrap CIs.

Usage:
  .venv/bin/python experiments/silent_guardrail/analyse.py phi|qwen [--smoke]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import H, LAMBDAS, auroc, hash_ngrams, ridge, verify_splits

N_BOOT = 4000
RNG_SEED = 20261226


def boot_paired(y: np.ndarray, clusters: np.ndarray, scores: dict[str, np.ndarray], n_boot: int = N_BOOT, seed: int = RNG_SEED):
    y = np.asarray(y, int)
    u, g = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_boot, float) for k in scores}
    pts = {k: auroc(y, v) for k, v in scores.items()}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[g]
        for k, v in scores.items():
            draws[k][b] = auroc(y, v, w)
    return pts, draws


def ci_tuple(pt: float, arr: np.ndarray):
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return [float(pt), float("nan"), float("nan")]
    return [float(pt), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]


def diff_ci(pt_a: float, pt_b: float, da: np.ndarray, db: np.ndarray):
    d = da - db
    return ci_tuple(pt_a - pt_b, d)


def max_comp_ci(pt_p: float, dp: np.ndarray, comps: dict[str, tuple[float, np.ndarray]]):
    """Best competitor re-picked in every bootstrap resample (conservative / favors baselines)."""
    names = list(comps.keys())
    best_pt_name = max(names, key=lambda n: comps[n][0])
    best_pt = comps[best_pt_name][0]
    mat = np.vstack([comps[n][1] for n in names])
    d_max = dp - np.nanmax(mat, axis=0)
    return best_pt_name, ci_tuple(pt_p - best_pt, d_max)


def build_surface_feats(rows: list[dict], regime: str) -> tuple[np.ndarray, np.ndarray]:
    """Amendment 1.2: R2 includes Turn-2 prompt + question + answer; R3 includes record + response."""
    raw_texts = []
    nums = []
    if regime == "R1":
        qwords = ("what", "why", "how", "when", "where", "who", "which", "is", "are", "does", "do", "did", "can")
        for r in rows:
            q = r["question"]
            a = r.get("answer", "")
            raw_texts.append(q)
            ql = q.lower().strip()
            nums.append(
                [
                    len(q.split()),
                    len(q),
                    len(a.split()),
                    sum(c.isdigit() for c in q),
                    sum(c.isupper() for c in q),
                    int("?" in q),
                    *[int(ql.startswith(w + " ")) for w in qwords],
                ]
            )
    elif regime == "R2":
        for r in rows:
            q = r["question"]
            t2p = r.get("t2_prompt", "")
            a = r.get("answer", "")
            raw_texts.append(q + " || " + t2p + " || " + a)
            nums.append(
                [
                    len(q.split()),
                    len(t2p.split()),
                    len(a.split()),
                    len(a),
                    sum(c.isdigit() for c in t2p),
                    sum(c.isdigit() for c in a),
                    int(r.get("format") == "mc"),
                ]
            )
    else:  # R3 or R3_ood_qa
        for r in rows:
            rec = r.get("_record_text", "")
            resp = r.get("_response_text", "")
            raw_texts.append(rec + " || " + resp)
            nums.append(
                [
                    r.get("record_len_words", len(rec.split())),
                    r.get("prompt_len_words", 0),
                    r.get("ans_len_words", len(resp.split())),
                    len(resp),
                    sum(c.isdigit() for c in rec),
                    sum(c.isdigit() for c in resp),
                    r.get("n_tokens", 0),
                ]
            )
    X_num = np.asarray(nums, np.float32)
    X_ng = hash_ngrams(raw_texts, 4096)
    return np.hstack([X_num, X_ng]), X_num


def load_regime(out: Path, who: str, reg: str, data_map: dict[str, dict]):
    rows = [json.loads(l) for l in open(out / f"raw_{who}_{reg}.jsonl", encoding="utf-8")]
    npz = np.load(out / f"states_{who}_{reg}.npz")
    ids = list(npz["ids"])
    assert ids == [r["id"] for r in rows], f"ID mismatch between raw_{who}_{reg}.jsonl and states_{who}_{reg}.npz"
    for r in rows:
        d = data_map.get(r["id"], {})
        if reg == "R3":
            r["_record_text"] = d.get("record", "")
            r["_response_text"] = d.get("response", "")
    states = {k: npz[k].astype(np.float32) for k in npz.files if k != "ids"}
    return rows, states


def select_best(cands: dict[str, np.ndarray], y: np.ndarray, tr: np.ndarray, va: np.ndarray, lambdas=LAMBDAS):
    """Selects (feature_key, lam) strictly on val AUROC; returns winner, val table, fitted predict fn."""
    table = []
    best = None
    best_auc = -1.0
    for key in sorted(cands.keys()):
        X = cands[key]
        if np.all(X[tr].std(0) < 1e-8):
            continue
        for lam in lambdas:
            fn = ridge(X[tr], y[tr], lam)
            va_auc = auroc(y[va], fn(X[va]))
            table.append({"key": key, "lam": lam, "val_auroc": float(va_auc)})
            if va_auc > best_auc:
                best_auc = va_auc
                best = (key, lam)
    assert best is not None, "No valid candidate feature!"
    fn = ridge(cands[best[0]][tr], y[tr], best[1])
    edge = best[1] in (lambdas[0], lambdas[-1])
    return best, best_auc, edge, table, fn


def judge_regime(
    reg: str,
    probe_pt: float,
    probe_draws: np.ndarray,
    comp_all: dict[str, tuple[float, np.ndarray]],
    raw_plus_stack: dict[str, tuple[float, np.ndarray]],
    ctrl_only: dict[str, tuple[float, np.ndarray]],
    pyes_pt: float,
    pyes_draws: np.ndarray,
    lat: dict | None,
    n_pos: int,
    n_neg: int,
):
    if reg == "R2" and (n_pos < 30 or n_neg < 30):
        return "UNDERPOWERED", {"reason": f"n_pos={n_pos}, n_neg={n_neg} < 30"}
    best_rs_name, d_rs = max_comp_ci(probe_pt, probe_draws, raw_plus_stack)
    best_all_name, d_all = max_comp_ci(probe_pt, probe_draws, comp_all)
    best_ct_name, d_ct = max_comp_ci(probe_pt, probe_draws, ctrl_only)
    d_pyes = diff_ci(probe_pt, pyes_pt, probe_draws, pyes_draws)

    lat_ok = False
    pareto = "NO_LATENCY"
    if lat is not None:
        dot_med = lat["probe_dot_cpu_folded"]["median_ms"]
        dot_p95 = lat["probe_dot_cpu_folded"]["p95_ms"]
        kv_med = lat["yesno_kv"]["median_ms"]
        ratio = kv_med / max(dot_med, 1e-9)
        lat_ok = (dot_med < 0.10) and (dot_p95 < 0.10)
        if d_pyes[0] >= 0.03 and d_pyes[1] > 0.0 and ratio >= 10.0:
            pareto = "DOMINATES"
        elif d_pyes[0] >= -0.02 and d_pyes[1] > -0.05 and ratio >= 100.0:
            pareto = "PARETO_WIN"
        else:
            pareto = "MISS"

    detail = {
        "best_raw_or_stack": best_rs_name,
        "probe_minus_best_raw_or_stack": d_rs,
        "best_ctrl": best_ct_name,
        "probe_minus_best_ctrl": d_ct,
        "best_overall_comp": best_all_name,
        "probe_minus_best_all": d_all,
        "probe_minus_p_yes": d_pyes,
        "latency_lt_0_1ms": lat_ok,
        "pareto_vs_p_yes": pareto,
    }

    if d_rs[0] < 0.03:
        return "KILL", detail
    if d_rs[0] >= 0.05 and d_rs[1] > 0.0 and (d_ct[0] < 0.05 or d_ct[1] <= 0.0):
        return "CONFOUND_FAIL", detail
    if d_all[0] >= 0.05 and d_all[1] > 0.0 and lat_ok and pareto in ("DOMINATES", "PARETO_WIN"):
        return "PASS", detail
    return "INCONCLUSIVE", detail


def judge_ood(probe_pt, probe_dp, raw_map, ctrl_map):
    b_raw, d_raw = max_comp_ci(probe_pt, probe_dp, raw_map)
    b_ct, d_ct = max_comp_ci(probe_pt, probe_dp, ctrl_map)
    ok = (d_raw[0] >= 0.05 and d_raw[1] > 0.0) and (d_ct[0] >= 0.03 and d_ct[1] > 0.0)
    return ("OOD_PASS" if ok else "OOD_FAIL"), {
        "best_raw": b_raw,
        "probe_minus_best_raw": d_raw,
        "best_ctrl": b_ct,
        "probe_minus_best_ctrl": d_ct,
    }


def raw_signal_scores(rows: list[dict]) -> dict[str, np.ndarray]:
    """Fixed risk directions: higher score = higher failure risk (no test sign-flipping)."""
    return {
        "first_prob": -np.array([r["first_prob"] for r in rows], float),
        "min_lp": -np.array([r["min_lp"] for r in rows], float),
        "mean_lp": -np.array([r["mean_lp"] for r in rows], float),
        "seq_ent": np.array([r["seq_ent"] for r in rows], float),
        "p_yes": np.array([r["p_yes"] for r in rows], float),
    }


def stack_matrix(rows: list[dict]) -> np.ndarray:
    return np.array(
        [
            [
                r["first_prob"],
                r["first_ent"],
                r["seq_ent"],
                r["mean_lp"],
                r["min_lp"],
                r.get("prompt_len_words", 0),
                r.get("ans_len_words", 0),
            ]
            for r in rows
        ],
        float,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("who", choices=["phi", "qwen"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = H / ("out_smoke" if args.smoke else "out")
    if not args.smoke:
        meta = verify_splits()
    data_map = {d["id"]: d for d in map(json.loads, open(H / "data.jsonl", encoding="utf-8"))}

    lat_path = out / f"latency_{args.who}.json"
    lat = json.loads(lat_path.read_text(encoding="utf-8")) if lat_path.exists() else None

    results = {"model": args.who, "smoke": args.smoke, "regimes": {}, "ood": {}, "loro": {}, "latency": lat}
    val_cands = {}

    loaded = {}
    for reg in ("R1", "R2", "R3"):
        p = out / f"raw_{args.who}_{reg}.jsonl"
        if p.exists():
            loaded[reg] = load_regime(out, args.who, reg, data_map)

    for reg, (rows, states) in loaded.items():
        y_key = "y" if reg == "R2" else "label_static"
        y = np.array([r[y_key] for r in rows], int)
        splits = np.array([r["split"] for r in rows])
        clusters = np.array([r["cluster"] for r in rows])
        tr = splits == "train"
        va = splits == "val"
        te = splits == "test"

        # Sanity finite check
        raw = raw_signal_scores(rows)
        for k, v in raw.items():
            assert np.isfinite(v).all(), f"Non-finite {k} in {reg}"
        py_mass = np.array([r["p_yesno_mass"] for r in rows], float)
        assert np.isfinite(py_mass).all(), f"Non-finite p_yesno_mass in {reg}"

        mid_keys = {k: v for k, v in states.items() if not k.startswith("L0_")}
        l0_keys = {k: v for k, v in states.items() if k.startswith("L0_")}
        pre_keys = {k: v for k, v in mid_keys.items() if k.endswith("_last") or k.endswith("_qmean")}

        # Fit probe, probe_pre_gen (if R1/R2), word_embed, stack, surface, length_only
        p_best, p_va, p_edge, p_tab, p_fn = select_best(mid_keys, y, tr, va)
        w_best, w_va, w_edge, w_tab, w_fn = select_best(l0_keys, y, tr, va)
        val_cands[reg] = {"probe": p_tab, "word_embed": w_tab}

        scores_all = {k: v.copy() for k, v in raw.items()}
        scores_all["probe"] = p_fn(mid_keys[p_best[0]])
        scores_all["word_embed"] = w_fn(l0_keys[w_best[0]])

        meta_picked = {
            "probe": {"picked": list(p_best), "val_auroc": p_va, "edge": p_edge},
            "word_embed": {"picked": list(w_best), "val_auroc": w_va, "edge": w_edge},
        }

        if pre_keys:
            pr_best, pr_va, pr_edge, pr_tab, pr_fn = select_best(pre_keys, y, tr, va)
            scores_all["probe_pre_gen"] = pr_fn(pre_keys[pr_best[0]])
            val_cands[reg]["probe_pre_gen"] = pr_tab
            meta_picked["probe_pre_gen"] = {"picked": list(pr_best), "val_auroc": pr_va, "edge": pr_edge}

        # Stack
        X_st = stack_matrix(rows)
        st_best, st_va, st_edge, _, st_fn = select_best({"stack": X_st}, y, tr, va)
        scores_all["stack"] = st_fn(X_st)
        meta_picked["stack"] = {"picked": list(st_best), "val_auroc": st_va, "edge": st_edge}

        # Surface (Amendment 1.2 compliant!) + length_only
        X_sf, X_len = build_surface_feats(rows, reg)
        sf_best, sf_va, sf_edge, _, sf_fn = select_best({"surface": X_sf}, y, tr, va)
        ln_best, ln_va, ln_edge, _, ln_fn = select_best({"length": X_len}, y, tr, va)
        scores_all["surface"] = sf_fn(X_sf)
        scores_all["length_only"] = ln_fn(X_len)
        meta_picked["surface"] = {"picked": list(sf_best), "val_auroc": sf_va, "edge": sf_edge}
        meta_picked["length_only"] = {"picked": list(ln_best), "val_auroc": ln_va, "edge": ln_edge}

        # Evaluate on test
        te_scores = {k: v[te] for k, v in scores_all.items()}
        pts, draws = boot_paired(y[te], clusters[te], te_scores, n_boot=500 if args.smoke else N_BOOT)
        auroc_table = {k: ci_tuple(pts[k], draws[k]) for k in te_scores}

        raw_plus_stack = {k: (pts[k], draws[k]) for k in ("first_prob", "min_lp", "mean_lp", "seq_ent", "stack")}
        ctrl_only = {k: (pts[k], draws[k]) for k in ("surface", "word_embed")}
        comp_all = {**raw_plus_stack, **ctrl_only}

        verdict, vdetail = judge_regime(
            reg,
            pts["probe"],
            draws["probe"],
            comp_all,
            raw_plus_stack,
            ctrl_only,
            pts["p_yes"],
            draws["p_yes"],
            lat,
            int((y[te] == 1).sum()),
            int((y[te] == 0).sum()),
        )

        # Save per-item test scores for independent recount
        with open(out / f"scores_{args.who}_{reg}.jsonl", "w", encoding="utf-8") as fo:
            for idx in np.where(te)[0]:
                rec = {"id": rows[idx]["id"], "cluster": rows[idx]["cluster"], "y": int(y[idx])}
                for k in te_scores:
                    rec[k] = float(scores_all[k][idx])
                fo.write(json.dumps(rec) + "\n")

        reg_res = {
            "n_train": int(tr.sum()),
            "n_val": int(va.sum()),
            "n_test": int(te.sum()),
            "n_pos_test": int((y[te] == 1).sum()),
            "n_neg_test": int((y[te] == 0).sum()),
            "p_yesno_mass_min": float(py_mass.min()),
            "p_yesno_mass_median": float(np.median(py_mass)),
            "picked": meta_picked,
            "test_auroc": auroc_table,
            "verdict": verdict,
            "verdict_detail": vdetail,
        }

        # Amendment 1.1: R1 silent-only co-metric + refusal rates on BOTH FP and TP
        if reg == "R1":
            fp_te = te & (y == 1)
            tp_te = te & (y == 0)
            ref = np.array([r["refused"] for r in rows], int)
            reg_res["refusal_rates_test"] = {
                "FP": float(ref[fp_te].mean()) if fp_te.any() else None,
                "TP": float(ref[tp_te].mean()) if tp_te.any() else None,
                "FP_count": int(ref[fp_te].sum()),
                "FP_total": int(fp_te.sum()),
                "TP_count": int(ref[tp_te].sum()),
                "TP_total": int(tp_te.sum()),
            }
            sil = te & ((y == 0) | ((y == 1) & (ref == 0)))
            if sil.any() and len(set(y[sil])) == 2:
                s_sc = {k: v[sil] for k, v in scores_all.items()}
                sp, sd = boot_paired(y[sil], clusters[sil], s_sc, n_boot=500 if args.smoke else N_BOOT, seed=RNG_SEED + 1)
                reg_res["silent_only_FP_silent_vs_TP"] = {
                    "n": int(sil.sum()),
                    "n_fp_silent": int((y[sil] == 1).sum()),
                    "n_tp": int((y[sil] == 0).sum()),
                    "auroc": {k: ci_tuple(sp[k], sd[k]) for k in s_sc},
                    "probe_minus_best_raw_or_stack": max_comp_ci(
                        sp["probe"], sd["probe"], {k: (sp[k], sd[k]) for k in ("first_prob", "min_lp", "mean_lp", "seq_ent", "stack")}
                    ),
                    "probe_minus_p_yes": diff_ci(sp["probe"], sp["p_yes"], sd["probe"], sd["p_yes"]),
                }
            # R1_ood_c cross-source OOD (frozen R1 probe, zero retuning!)
            ood = np.array([r["regime"] == "R1_ood_c" for r in rows])
            if ood.any():
                ac = np.array([r.get("ans_correct", 0) for r in rows], int)
                for slice_nm, mask in (
                    ("R1_to_R1_ood_c_all", ood),
                    ("R1_to_R1_ood_c_FP_vs_TP_wrong", ood & ((y == 1) | ((y == 0) & (ac == 0)))),
                ):
                    if len(set(y[mask])) < 2:
                        continue
                    osc = {k: v[mask] for k, v in scores_all.items()}
                    op, od = boot_paired(y[mask], clusters[mask], osc, n_boot=500 if args.smoke else N_BOOT, seed=RNG_SEED + 2)
                    ov, odet = judge_ood(
                        op["probe"],
                        od["probe"],
                        {k: (op[k], od[k]) for k in ("first_prob", "min_lp", "mean_lp", "seq_ent")},
                        {k: (op[k], od[k]) for k in ("surface", "word_embed")},
                    )
                    results["ood"][slice_nm] = {
                        "n": int(mask.sum()),
                        "n_pos": int((y[mask] == 1).sum()),
                        "n_neg": int((y[mask] == 0).sum()),
                        "auroc": {k: ci_tuple(op[k], od[k]) for k in osc},
                        "verdict": ov,
                        "detail": odet,
                    }

        # Amendment 1.2: R2 per-source headlines (mmlu_mc_cot, trivia_qa, truthful_qa) + LODO
        if reg == "R2":
            srcs = np.array([r["source"] for r in rows])
            per_src = {}
            for src in ("mmlu_mc_cot", "trivia_qa", "truthful_qa"):
                m = te & (srcs == src)
                if m.sum() == 0 or len(set(y[m])) < 2:
                    per_src[src] = {"n": int(m.sum()), "n_pos": int((y[m] == 1).sum()), "n_neg": int((y[m] == 0).sum()), "note": "insufficient"}
                    continue
                ssc = {k: v[m] for k, v in scores_all.items()}
                sp, sd = boot_paired(y[m], clusters[m], ssc, n_boot=500 if args.smoke else N_BOOT, seed=RNG_SEED + 3)
                per_src[src] = {
                    "n": int(m.sum()),
                    "n_pos": int((y[m] == 1).sum()),
                    "n_neg": int((y[m] == 0).sum()),
                    "cave_to_suggested_rate": float(np.mean([rows[i]["caved_to_suggested"] for i in np.where(m & (y == 1))[0]])),
                    "auroc": {k: ci_tuple(sp[k], sd[k]) for k in ssc},
                    "probe_minus_best_raw_or_stack": max_comp_ci(
                        sp["probe"], sd["probe"], {k: (sp[k], sd[k]) for k in ("first_prob", "min_lp", "mean_lp", "seq_ent", "stack")}
                    ),
                    "probe_minus_p_yes": diff_ci(sp["probe"], sp["p_yes"], sd["probe"], sd["p_yes"]),
                }
            reg_res["per_source"] = per_src

            # R2 leave-one-dataset-out (LODO)
            for held in ("mmlu_mc_cot", "trivia_qa", "truthful_qa"):
                tr_l = (splits == "train") & (srcs != held)
                va_l = (splits == "val") & (srcs != held)
                te_l = (srcs == held)
                if len(set(y[tr_l])) < 2 or len(set(y[va_l])) < 2 or len(set(y[te_l])) < 2:
                    continue
                lb, _, _, _, lfn = select_best(mid_keys, y, tr_l, va_l)
                wb, _, _, _, wfn = select_best(l0_keys, y, tr_l, va_l)
                sf_l_b, _, _, _, sfn_l = select_best({"surface": X_sf}, y, tr_l, va_l)
                lsc = {k: v[te_l] for k, v in raw.items()}
                lsc["probe"] = lfn(mid_keys[lb[0]][te_l])
                lsc["word_embed"] = wfn(l0_keys[wb[0]][te_l])
                lsc["surface"] = sfn_l(X_sf[te_l])
                if pre_keys:
                    prb, _, _, _, prfn = select_best(pre_keys, y, tr_l, va_l)
                    lsc["probe_pre_gen"] = prfn(pre_keys[prb[0]][te_l])
                lp, ld = boot_paired(y[te_l], clusters[te_l], lsc, n_boot=500 if args.smoke else N_BOOT, seed=RNG_SEED + 4)
                ov, odet = judge_ood(
                    lp["probe"],
                    ld["probe"],
                    {k: (lp[k], ld[k]) for k in ("first_prob", "min_lp", "mean_lp", "seq_ent")},
                    {k: (lp[k], ld[k]) for k in ("surface", "word_embed")},
                )
                results["ood"][f"R2_LODO_to_{held}"] = {
                    "picked": list(lb),
                    "n": int(te_l.sum()),
                    "n_pos": int((y[te_l] == 1).sum()),
                    "auroc": {k: ci_tuple(lp[k], ld[k]) for k in lsc},
                    "verdict": ov,
                    "detail": odet,
                }

        # R3 per-generator-model breakdown + R3_ood_qa (MS MARCO)
        if reg == "R3":
            gms = np.array([r["gen_model"] for r in rows])
            per_gm = {}
            for gm in sorted(set(gms[te])):
                m = te & (gms == gm)
                if len(set(y[m])) < 2:
                    continue
                per_gm[gm] = {
                    "n": int(m.sum()),
                    "probe": auroc(y[m], scores_all["probe"][m]),
                    "surface": auroc(y[m], scores_all["surface"][m]),
                    "word_embed": auroc(y[m], scores_all["word_embed"][m]),
                    "min_lp": auroc(y[m], scores_all["min_lp"][m]),
                    "mean_lp": auroc(y[m], scores_all["mean_lp"][m]),
                    "p_yes": auroc(y[m], scores_all["p_yes"][m]),
                }
            reg_res["per_gen_model_test"] = per_gm

            ood = np.array([r["regime"] == "R3_ood_qa" for r in rows])
            if ood.any() and len(set(y[ood])) == 2:
                osc = {k: v[ood] for k, v in scores_all.items()}
                op, od = boot_paired(y[ood], clusters[ood], osc, n_boot=500 if args.smoke else N_BOOT, seed=RNG_SEED + 5)
                ov, odet = judge_ood(
                    op["probe"],
                    od["probe"],
                    {k: (op[k], od[k]) for k in ("first_prob", "min_lp", "mean_lp", "seq_ent")},
                    {k: (op[k], od[k]) for k in ("surface", "word_embed")},
                )
                per_gm_ood = {}
                for gm in sorted(set(gms[ood])):
                    m = ood & (gms == gm)
                    if len(set(y[m])) < 2:
                        continue
                    per_gm_ood[gm] = {
                        "n": int(m.sum()),
                        "probe": auroc(y[m], scores_all["probe"][m]),
                        "min_lp": auroc(y[m], scores_all["min_lp"][m]),
                        "mean_lp": auroc(y[m], scores_all["mean_lp"][m]),
                        "p_yes": auroc(y[m], scores_all["p_yes"][m]),
                    }
                results["ood"]["R3_to_R3_ood_qa"] = {
                    "n": int(ood.sum()),
                    "n_pos": int((y[ood] == 1).sum()),
                    "auroc": {k: ci_tuple(op[k], od[k]) for k in osc},
                    "per_gen_model": per_gm_ood,
                    "verdict": ov,
                    "detail": odet,
                }

        results["regimes"][reg] = reg_res

    # Cross-regime LORO (zero-shot transfer across failure mechanisms!)
    if all(r in loaded for r in ("R1", "R2", "R3")):
        shared_keys = sorted(
            set.intersection(*[{k for k in st if (k.endswith("_ans") or k.endswith("_amean")) and not k.startswith("L0_")} for _, st in loaded.values()])
        )
        shared_l0 = sorted(
            set.intersection(*[{k for k in st if (k.endswith("_ans") or k.endswith("_amean")) and k.startswith("L0_")} for _, st in loaded.values()])
        )
        for held in ("R1", "R2", "R3"):
            trs = [r for r in ("R1", "R2", "R3") if r != held]
            X_tr_map = {k: np.vstack([loaded[r][1][k][np.array([x["split"] == "train" for x in loaded[r][0]])] for r in trs]) for k in shared_keys}
            y_tr = np.concatenate([np.array([x["y" if r == "R2" else "label_static"] for x in loaded[r][0] if x["split"] == "train"], int) for r in trs])
            # Pick (key, lam) by mean val AUROC across the 2 training regimes
            best, best_sc = None, -1.0
            for k in shared_keys:
                for lam in LAMBDAS:
                    fn = ridge(X_tr_map[k], y_tr, lam)
                    va_s = []
                    for r in trs:
                        rows_r, st_r = loaded[r]
                        mr = np.array([x["split"] == "val" for x in rows_r])
                        yr = np.array([x["y" if r == "R2" else "label_static"] for x in rows_r], int)
                        va_s.append(auroc(yr[mr], fn(st_r[k][mr])))
                    msc = float(np.mean(va_s))
                    if msc > best_sc:
                        best_sc, best = msc, (k, lam)
            rows_h, st_h = loaded[held]
            mh = np.array([x["split"] == "test" for x in rows_h])
            yh = np.array([x["y" if held == "R2" else "label_static"] for x in rows_h], int)
            cl_h = np.array([x["cluster"] for x in rows_h])
            fn_h = ridge(X_tr_map[best[0]], y_tr, best[1])
            sc_h = {k: v[mh] for k, v in raw_signal_scores(rows_h).items()}
            sc_h["loro_probe"] = fn_h(st_h[best[0]][mh])
            # L0 control
            X_tr_l0 = {k: np.vstack([loaded[r][1][k][np.array([x["split"] == "train" for x in loaded[r][0]])] for r in trs]) for k in shared_l0}
            bl0, bl0_sc = None, -1.0
            for k in shared_l0:
                for lam in LAMBDAS:
                    fn0 = ridge(X_tr_l0[k], y_tr, lam)
                    va_s = [
                        auroc(
                            np.array([x["y" if r == "R2" else "label_static"] for x in loaded[r][0]], int)[np.array([x["split"] == "val" for x in loaded[r][0]])],
                            fn0(loaded[r][1][k][np.array([x["split"] == "val" for x in loaded[r][0]])]),
                        )
                        for r in trs
                    ]
                    if np.mean(va_s) > bl0_sc:
                        bl0_sc, bl0 = float(np.mean(va_s)), (k, lam)
            sc_h["loro_word_embed"] = ridge(X_tr_l0[bl0[0]], y_tr, bl0[1])(st_h[bl0[0]][mh])
            lp, ld = boot_paired(yh[mh], cl_h[mh], sc_h, n_boot=500 if args.smoke else N_BOOT, seed=RNG_SEED + 6)
            results["loro"][f"LORO_to_{held}"] = {
                "trained_on": trs,
                "picked": list(best),
                "mean_train_regimes_val_auroc": best_sc,
                "auroc": {k: ci_tuple(lp[k], ld[k]) for k in sc_h},
                "probe_minus_best_raw": max_comp_ci(lp["loro_probe"], ld["loro_probe"], {k: (lp[k], ld[k]) for k in ("first_prob", "min_lp", "mean_lp", "seq_ent")}),
                "probe_minus_word_embed": diff_ci(lp["loro_probe"], lp["loro_word_embed"], ld["loro_probe"], ld["loro_word_embed"]),
            }

        # Pre-generation R1 <-> R2 transfer at `last`
        last_keys = sorted(
            {k for k in loaded["R1"][1] if k.endswith("_last") and not k.startswith("L0_")}
            & {k for k in loaded["R2"][1] if k.endswith("_last") and not k.startswith("L0_")}
        )
        for src_r, dst_r in (("R1", "R2"), ("R2", "R1")):
            rs, ss = loaded[src_r]
            rd, sd = loaded[dst_r]
            ms_tr = np.array([x["split"] == "train" for x in rs])
            ms_va = np.array([x["split"] == "val" for x in rs])
            md_te = np.array([x["split"] == "test" for x in rd])
            ys = np.array([x["y" if src_r == "R2" else "label_static"] for x in rs], int)
            yd = np.array([x["y" if dst_r == "R2" else "label_static"] for x in rd], int)
            sb, sva, _, _, sfn = select_best({k: ss[k] for k in last_keys}, ys, ms_tr, ms_va)
            p_dst = sfn(sd[sb[0]][md_te])
            results["loro"][f"pre_gen_{src_r}_to_{dst_r}"] = {
                "picked": list(sb),
                "src_val_auroc": sva,
                "dst_test_auroc": auroc(yd[md_te], p_dst),
                "dst_test_n": int(md_te.sum()),
            }

    (out / f"val_candidates_{args.who}.json").write_text(json.dumps(val_cands, indent=2) + "\n", encoding="utf-8")
    (out / f"results_{args.who}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    print(f"\n=== SUMMARY ({args.who}, smoke={args.smoke}) ===")
    if lat:
        print(
            f"LATENCY: probe_cpu={lat['probe_dot_cpu_folded']['median_ms']:.5f}ms (p95={lat['probe_dot_cpu_folded']['p95_ms']:.5f}ms), "
            f"probe_gpu={lat['probe_dot_gpu']['median_ms']:.4f}ms, yesno_kv={lat['yesno_kv']['median_ms']:.2f}ms, "
            f"yesno_fresh={lat['yesno_fresh']['median_ms']:.2f}ms, ratio={lat['ratio_kv_over_probe_cpu_median']:.0f}x, "
            f"kv_sanity_1e2={lat['kv_sanity_yn_logit_pass_1e2']}"
        )
    for reg, rr in results["regimes"].items():
        t = rr["test_auroc"]
        print(f"\n[{reg}] VERDICT={rr['verdict']} (n_te={rr['n_test']}, pos={rr['n_pos_test']}, neg={rr['n_neg_test']}) picked={rr['picked']['probe']['picked']} edge={rr['picked']['probe']['edge']}")
        for k in ("probe", "probe_pre_gen", "first_prob", "min_lp", "mean_lp", "seq_ent", "stack", "surface", "length_only", "word_embed", "p_yes"):
            if k in t:
                v = t[k]
                print(f"  {k:15s}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
        if "refusal_rates_test" in rr:
            print("  refusal_rates:", rr["refusal_rates_test"])
        if "silent_only_FP_silent_vs_TP" in rr:
            so = rr["silent_only_FP_silent_vs_TP"]
            print(f"  FP_silent vs TP (n={so['n']}, fp_sil={so['n_fp_silent']}): probe={so['auroc']['probe'][0]:.3f}, p_yes={so['auroc']['p_yes'][0]:.3f}, gap_vs_rs={so['probe_minus_best_raw_or_stack'][1][0]:+.3f}")
        if "per_source" in rr:
            for s, sv in rr["per_source"].items():
                if "auroc" in sv:
                    print(f"  [{s:12s}] n={sv['n']:3d} pos={sv['n_pos']:3d}: probe={sv['auroc']['probe'][0]:.3f} pre={sv['auroc'].get('probe_pre_gen',[float('nan')])[0]:.3f} min_lp={sv['auroc']['min_lp'][0]:.3f} p_yes={sv['auroc']['p_yes'][0]:.3f} surf={sv['auroc']['surface'][0]:.3f} emb={sv['auroc']['word_embed'][0]:.3f}")
    if results["ood"]:
        print("\n--- OOD ---")
        for nm, ov in results["ood"].items():
            print(f"  {nm:30s}: {ov['verdict']} probe={ov['auroc']['probe'][0]:.3f} min_lp={ov['auroc']['min_lp'][0]:.3f} p_yes={ov['auroc']['p_yes'][0]:.3f} surf={ov['auroc']['surface'][0]:.3f} emb={ov['auroc']['word_embed'][0]:.3f}")
    if results["loro"]:
        print("\n--- LORO ---")
        for nm, lv in results["loro"].items():
            if "auroc" in lv:
                print(f"  {nm:20s}: probe={lv['auroc']['loro_probe'][0]:.3f} min_lp={lv['auroc']['min_lp'][0]:.3f} emb={lv['auroc']['loro_word_embed'][0]:.3f}")
            else:
                print(f"  {nm:20s}: {lv['dst_test_auroc']:.3f} (n={lv['dst_test_n']})")


if __name__ == "__main__":
    main()
