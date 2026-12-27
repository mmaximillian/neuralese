"""Stage 0 checkpointed s0 runner (splits stage0.py s0 into 3 fast <=7m GPU chunks + 1s CPU merge).
Exact same locked.json, seeds, math, and pre-registered gate as stage0.py — zero changes to any hyperparameter.
  p1    unmodified, english, memit_stack20 (+real weights, leak, col, controls), memit_static_stack20
  p2    memit_single, memit_single_sum, single_layer_t3 (single, stack20 sum, stack20 joint)
  p3    memit_stack5 (28 groups)
  merge merges parts/*.jsonl -> raw.jsonl, leak.jsonl, collateral.jsonl, verdict.json
"""
import collections, gc, json, sys, time
import numpy as np
from common import *
from engine import *
import memit
from stage0 import (
    OUT, STATS, make_groups, jsonl_write, ask, dis_golds,
    leak_pairs_for_groups, load_layer_stats, load_donor_means_npz,
)

PARTS = OUT / "parts"

def _setup_s0():
    PARTS.mkdir(parents=True, exist_ok=True)
    lk = json.load(open(OUT / "locked.json"))
    cfg, cfg_static = lk["locked"], lk.get("locked_static")
    E, B, F, don = load_data("s0")
    assert len(E) == 140
    ft = [f for f in F if f["split"] == "test"]
    grps20 = make_groups(E, sz=20, seed=5)
    grps5 = make_groups(E, sz=5, seed=5)
    at = {e["id"]: i for i, e in enumerate(E)}
    wr = np.array([at[e["wrong_id"]] for e in E])
    d_mu = load_donor_means_npz(STATS / "donor_mu.npz")
    return cfg, cfg_static, E, ft, grps20, grps5, at, wr, d_mu

def _save_hashes():
    hashes = {fn: fsha(H / fn) for fn in ("SPEC.md", "splits.json", "common.py", "engine.py", "memit.py", "stage0.py", "run_s0_parts.py")}
    hashes["locked.json"] = fsha(OUT / "locked.json")
    (OUT / "code_hashes_stage0.txt").write_text("\n".join(f"{v}  {k}" for k, v in hashes.items()) + "\n")

def _prep_prompts(lm, E, ft):
    J = ask(lm, E)
    it = [lm.ids(p, E[i]["name"]) for i, _, p in J]
    it_by_e = [it[4 * i:4 * i + 4] for i in range(len(E))]
    itr = [lm.ids(realq(f), f["subject"]) for f in ft]
    bp = PARTS / "real_base.json"
    if bp.exists():
        rb = json.load(open(bp))
        b_real_tx, ok_real = rb["txt"], np.array(rb["hit"], int)
    else:
        b_real_tx = lm.answer(itr, batch=64)[0]
        ok_real = np.array([hit(t, golds(f), True) for t, f in zip(b_real_tx, ft)], int)
        json.dump(dict(txt=b_real_tx, hit=ok_real.tolist(), acc=float(ok_real.mean())), open(bp, "w"))
    return J, it, it_by_e, itr, b_real_tx, ok_real

def _make_loggers(E, ft, J, wr, b_real_tx, ok_real, raw_rows, col_rows):
    def log_col(arm, label, tx_r, gm_r):
        h_r = np.array([hit(t, golds(f), True) for t, f in zip(tx_r, ft)], int)
        for j, (t, g) in enumerate(zip(tx_r, gm_r)):
            f = ft[j]
            col_rows.append(dict(arm=arm, edit_id=label, real_id=f["id"], relation=f["relation"], object=f["object"],
                                 prompt=realq(f), golds=golds(f), got_unedited=b_real_tx[j], got_edited=t,
                                 max_gain=round(float(g), 4), hit_unedited=int(ok_real[j]), hit_edited=int(h_r[j])))
        return float(100.0 * (ok_real - h_r).mean())

    def log_rec(arm, e_indices, tx, gn, grp_id=None, other_idx_map=None, prompt_indices=None):
        for pos, i in enumerate(e_indices):
            e = E[i]
            pi = prompt_indices[pos] if prompt_indices is not None else i
            oi = other_idx_map[i] if other_idx_map is not None else wr[i]
            w = E[oi]
            for q_i, q in enumerate(QS):
                t = tx[4 * pos + q_i]
                g = gn[4 * pos + q_i]
                raw_rows.append(dict(arm=arm, group=grp_id, id=e["id"], asked_id=E[pi]["id"], name=e["name"], relation=e["relation"],
                                     cluster=e["cluster"], query=q, prompt=J[4 * pi + q_i][2], want=e["object"],
                                     golds=golds(e), other_value=w["object"], other_golds=golds(w), got=t,
                                     gain=round(float(g), 4), hit=int(hit(t, golds(e))),
                                     hit_start=int(hit(t, golds(e), True)), hit_other=int(hit(t, golds(w)))))
    return log_col, log_rec

def run_p1():
    cfg, cfg_static, E, ft, grps20, _, _, wr, d_mu = _setup_s0()
    _save_hashes()
    raw_rows, leak_rows, col_rows = [], [], []
    m_ctx = len(WRITE_CTX)
    lp20 = leak_pairs_for_groups(E, grps20, k_per=3, seed=11)
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J, it, it_by_e, itr, b_real_tx, ok_real = _prep_prompts(lm, E, ft)
        say("p1 real_test unedited acc:", round(100.0 * ok_real.mean(), 2))
        log_col, log_rec = _make_loggers(E, ft, J, wr, b_real_tx, ok_real, raw_rows, col_rows)
        # unmodified & english_explanation
        tx_un, gn_un, _ = lm.answer(it, batch=64)
        log_rec("unmodified", list(range(len(E))), tx_un, gn_un)
        un_q0 = {i: tx_un[4 * i] for i in range(len(E))}
        json.dump(un_q0, open(PARTS / "un_q0.json", "w"))
        told_it = [lm.ids(fill(T[E[i]["relation"]]["told"], E[i]["name"], E[i]["object"]) + "\n" + p, E[i]["name"]) for i, _, p in J]
        tx_en, gn_en, _ = lm.answer(told_it, batch=64)
        log_rec("english_explanation", list(range(len(E))), tx_en, gn_en)
        say("unmodified & english_explanation done")

        def run_stack20_cfg(arm, c, do_real=False, do_controls=False):
            diags, col_d, r_mism = [], [], []
            rng_c = np.random.default_rng(7)
            lays = c["layers"]
            M_c = len(lays)
            l_end_c = lays[-1]
            rels_g = [[E[i]["relation"] for i in g] for g in grps20]
            z_star_g = [np.stack([d_mu[l_end_c][(E[i]["relation"], E[i]["object"])] for i in g]).astype(np.float64) for g in grps20]
            flat_pos = [(gi, pos, i) for gi, g in enumerate(grps20) for pos, i in enumerate(g)]
            w_all = [lm.ids(fill(ctx, E[i]["name"]), E[i]["name"]) for _, _, i in flat_pos for ctx in WRITE_CTX]
            f_all = [lm.ids(fill("Fact: {X}", E[i]["name"]), E[i]["name"]) for _, _, i in flat_pos]
            w_grp_of = np.array([gi for gi, _, _ in flat_pos for _ in WRITE_CTX])
            f_grp_of = np.array([gi for gi, _, _ in flat_pos])
            edits_by_g = [{} for _ in grps20]
            dg_by_g = [[0.0, 0.0, 0.0] for _ in grps20]
            static_cap_w = static_cap_f = None
            for li_pos, l in enumerate(lays):
                clear()
                C_neu, C_bg, mu_bg = load_layer_stats(l)
                C0 = memit.build_preconditioner(C_neu, C_bg if c["beta"] > 0 else None, beta=c["beta"], lam=c["lam"], inplace=True)
                del C_bg
                L_chol = memit.cholesky_factor(C0)
                del C0, C_neu
                gc.collect()
                if c["mode"] == "static":
                    if li_pos == 0:
                        static_cap_w = lm.capture(w_all, lays, batch=64)
                        static_cap_f = lm.capture(f_all, [l_end_c], batch=64)
                    cw_l, cf_l = static_cap_w[(l, "a")], static_cap_f[(l_end_c, "out")]
                else:
                    if li_pos == 0:
                        cw_all = lm.capture(w_all, [l], batch=64)
                        cf_all = lm.capture(f_all, [l_end_c], batch=64)
                        cw_l, cf_l = cw_all[(l, "a")], cf_all[(l_end_c, "out")]
                    else:
                        cw_l = np.zeros((len(w_all), lm.dff), np.float32)
                        cf_l = np.zeros((len(f_all), lm.d), np.float32)
                        for gi, g in enumerate(grps20):
                            N = len(g)
                            wm = np.where(w_grp_of == gi)[0]
                            fm = np.where(f_grp_of == gi)[0]
                            ix_w = np.repeat(np.arange(N)[None, :], len(wm), 0)
                            ix_f = np.repeat(np.arange(N)[None, :], len(fm), 0)
                            cw_l[wm] = lm.capture([w_all[k] for k in wm], [l], edits={ll: (D, K, ix_w) for ll, (D, K, _) in edits_by_g[gi].items()}, batch=64)[(l, "a")]
                            cf_l[fm] = lm.capture([f_all[k] for k in fm], [l_end_c], edits={ll: (D, K, ix_f) for ll, (D, K, _) in edits_by_g[gi].items()}, batch=64)[(l_end_c, "out")]
                for gi, g in enumerate(grps20):
                    N = len(g)
                    wm = np.where(w_grp_of == gi)[0]
                    fm = np.where(f_grp_of == gi)[0]
                    K_raw = cw_l[wm].reshape(N, m_ctx, -1).mean(1).astype(np.float64)
                    h_cur = cf_l[fm].astype(np.float64)
                    denom = M_c if c["mode"] == "static" else (M_c - li_pos)
                    R_i = (c["alpha"] * (z_star_g[gi] - h_cur) / denom).astype(np.float32)
                    K_use = memit.center_keys(K_raw, rels_g[gi], mu_bg if c["center"] else None)
                    Z = memit.solve_with_chol(L_chol, K_use)
                    K_eff, G = memit.solve_dual_from_Z(Z, K_use, rho=c["rho"])
                    edits_by_g[gi][l] = (R_i, K_eff, np.arange(N))
                    mu_mat = np.stack([mu_bg[r] for r in rels_g[gi]]).astype(np.float64)
                    dg_by_g[gi][0] = max(dg_by_g[gi][0], float(np.abs((mu_mat * K_eff).sum(1)).max()))
                    try:
                        dg_by_g[gi][1] = max(dg_by_g[gi][1], float(np.linalg.cond(G)))
                    except Exception:
                        pass
                    dg_by_g[gi][2] = max(dg_by_g[gi][2], float(np.linalg.norm(K_eff, axis=1).max()))
                del L_chol
                gc.collect()
            del static_cap_w, static_cap_f
            clear()
            for gi, g in enumerate(grps20):
                Es = [E[i] for i in g]
                edits = edits_by_g[gi]
                diags.append(dict(max_mu_bg_proj=round(dg_by_g[gi][0], 5), max_cond_G=round(dg_by_g[gi][1], 2), max_k_eff_norm=round(dg_by_g[gi][2], 5)))
                N = len(g)
                it_g = [it_by_e[i][q] for i in g for q in range(4)]
                ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
                ed_g = {l: (D, K, ix_g) for l, (D, K, _) in edits.items()}
                tx_g, gn_g, _ = lm.answer(it_g, edits=ed_g, batch=64)
                log_rec(arm, g, tx_g, gn_g, grp_id=gi)
                if do_real:
                    dW_l = {l: memit.dense_delta_W(D, K) for l, (D, K, _) in edits.items()}
                    tx_d = lm.answer_dense_multi(it_g, dW_l, batch=64)
                    log_rec(f"{arm}_real_weights", g, tx_d, np.zeros(len(it_g)), grp_id=gi)
                    r_mism.append(int(sum(hit(x, golds(Es[k // 4])) != hit(y, golds(Es[k // 4])) for k, (x, y) in enumerate(zip(tx_g, tx_d)))))
                lps = [x for x in lp20 if x[0] == gi]
                it_l = [it_by_e[j][0] for _, _, j in lps]
                ix_l = np.repeat(np.arange(N)[None, :], len(it_l), 0)
                tx_l, gn_l, _ = lm.answer(it_l, edits={l: (D, K, ix_l) for l, (D, K, _) in edits.items()}, batch=64)
                for t, g_val, (_, i, j) in zip(tx_l, gn_l, lps):
                    leak_rows.append(dict(arm=arm, kind="heldout", group=gi, id=E[i]["id"], asked=E[j]["id"],
                                          relation=E[i]["relation"], cluster=E[i]["cluster"], prompt=J[4 * j][2],
                                          golds=golds(E[i]), got=t, got_unedited=un_q0[j], gain=round(float(g_val), 4),
                                          hit=int(hit(t, golds(E[i]))), hit_unedited=int(hit(un_q0[j], golds(E[i])))))
                ix_r = np.repeat(np.arange(N)[None, :], len(itr), 0)
                tx_r, _, gm_r = lm.answer(itr, edits={l: (D, K, ix_r) for l, (D, K, _) in edits.items()}, batch=64)
                col_d.append(log_col(arm, f"{arm}-g{gi}", tx_r, gm_r))
                if do_controls:
                    seen_i, we_pairs = set(), []
                    for _, i, j in lps:
                        if i not in seen_i:
                            seen_i.add(i); we_pairs.append((i, j))
                    it_we = [it_by_e[j][q] for _, j in we_pairs for q in range(4)]
                    ix_we = np.repeat(np.arange(N)[None, :], len(it_we), 0)
                    tx_we, gn_we, _ = lm.answer(it_we, edits={l: (D, K, ix_we) for l, (D, K, _) in edits.items()}, batch=64)
                    log_rec("stack20_wrong_entity", [i for i, _ in we_pairs], tx_we, gn_we, grp_id=gi, prompt_indices=[j for _, j in we_pairs])
                    ed_rv = {}
                    for l, (D, K, _) in edits.items():
                        rnd = rng_c.normal(size=D.shape)
                        rnd *= np.linalg.norm(D, axis=1, keepdims=True) / np.maximum(np.linalg.norm(rnd, axis=1, keepdims=True), 1e-12)
                        ed_rv[l] = (rnd.astype(np.float32), K, ix_g)
                    tx_rv, gn_rv, _ = lm.answer(it_g, edits=ed_rv, batch=64)
                    log_rec("stack20_random_value", g, tx_rv, gn_rv, grp_id=gi)
                    perm = []
                    for pos, i in enumerate(g):
                        cands = [p2 for p2, j in enumerate(g) if p2 != pos and E[j]["relation"] == E[i]["relation"] and dis_golds(E[i], E[j])]
                        if not cands:
                            cands = [p2 for p2, j in enumerate(g) if p2 != pos and dis_golds(E[i], E[j])]
                        perm.append(int(rng_c.choice(cands)))
                    swap_map = {g[pos]: g[perm[pos]] for pos in range(N)}
                    tx_sw, gn_sw, _ = lm.answer(it_g, edits={l: (D[perm], K, ix_g) for l, (D, K, _) in edits.items()}, batch=64)
                    log_rec("stack20_wrong_value_swap", g, tx_sw, gn_sw, grp_id=gi, other_idx_map=swap_map)
            return diags, col_d, r_mism

        diags20, col20, mism20 = run_stack20_cfg("memit_stack20", cfg, do_real=True, do_controls=True)
        say("memit_stack20 done; col mean=", round(float(np.mean(col20)), 2), "mism=", mism20)
        if cfg["mode"] == "iterative" and cfg_static is not None:
            diags_st, col_st, _ = run_stack20_cfg("memit_static_stack20", cfg_static, do_real=False, do_controls=False)
            say("memit_static_stack20 (diag) done; col mean=", round(float(np.mean(col_st)), 2))
        assert lm.weight_hash() == w0
    jsonl_write(PARTS / "raw_p1.jsonl", raw_rows)
    jsonl_write(PARTS / "leak_p1.jsonl", leak_rows)
    jsonl_write(PARTS / "col_p1.jsonl", col_rows)
    json.dump(dict(diag_stack20=diags20, real_weight_mismatches=mism20), open(PARTS / "meta_p1.json", "w"), indent=1)
    say("P1 DONE")

def run_p2():
    cfg, _, E, ft, grps20, _, _, wr, d_mu = _setup_s0()
    raw_rows, col_rows = [], []
    single_lays = cfg["layers"]
    M_s, l_end_s, n_E, m_ctx = len(single_lays), single_lays[-1], len(E), len(WRITE_CTX)
    rels_E = [e["relation"] for e in E]
    z_star_E = np.stack([d_mu[l_end_s][(e["relation"], e["object"])] for e in E]).astype(np.float64)
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J, it, it_by_e, itr, b_real_tx, ok_real = _prep_prompts(lm, E, ft)
        log_col, log_rec = _make_loggers(E, ft, J, wr, b_real_tx, ok_real, raw_rows, col_rows)
        w_all_E = [lm.ids(fill(c, e["name"]), e["name"]) for e in E for c in WRITE_CTX]
        f_all_E = [lm.ids(fill("Fact: {X}", e["name"]), e["name"]) for e in E]
        single_by_l = {}
        cap_w0 = cap_f0 = None
        for li_pos, l in enumerate(single_lays):
            clear()
            C_neu, C_bg, mu_bg = load_layer_stats(l)
            C0 = memit.build_preconditioner(C_neu, C_bg if cfg["beta"] > 0 else None, beta=cfg["beta"], lam=cfg["lam"], inplace=True)
            del C_bg
            L_chol = memit.cholesky_factor(C0)
            del C0, C_neu
            gc.collect()
            if cfg["mode"] == "static" or li_pos == 0:
                if li_pos == 0:
                    cap_w0 = lm.capture(w_all_E, single_lays if cfg["mode"] == "static" else [l], batch=64)
                    cap_f0 = lm.capture(f_all_E, [l_end_s], batch=64)
                cw_c, cf_c = cap_w0, cap_f0
            else:
                ix_w = np.repeat(np.arange(n_E), m_ctx)[:, None]
                ix_f = np.arange(n_E)[:, None]
                cw_c = lm.capture(w_all_E, [l], edits={ll: (D, K, ix_w) for ll, (D, K) in single_by_l.items()}, batch=64)
                cf_c = lm.capture(f_all_E, [l_end_s], edits={ll: (D, K, ix_f) for ll, (D, K) in single_by_l.items()}, batch=64)
            K_raw = cw_c[(l, "a")].reshape(n_E, m_ctx, -1).mean(1).astype(np.float64)
            h_cur = cf_c[(l_end_s, "out")].astype(np.float64)
            denom = M_s if cfg["mode"] == "static" else (M_s - li_pos)
            R_l = (cfg["alpha"] * (z_star_E - h_cur) / denom).astype(np.float32)
            K_use = memit.center_keys(K_raw, rels_E, mu_bg if cfg["center"] else None)
            Z = memit.solve_with_chol(L_chol, K_use)
            K_eff = (Z / ((Z * K_use).sum(1, keepdims=True) * (1.0 + float(cfg["rho"])))).astype(np.float32)
            single_by_l[l] = (R_l, K_eff)
            del L_chol
            gc.collect()
        ix1_all = np.repeat(np.arange(n_E), 4)[:, None]
        tx_1, gn_1, _ = lm.answer(it, edits={l: (D, K, ix1_all) for l, (D, K) in single_by_l.items()}, batch=64)
        log_rec("memit_single", list(range(n_E)), tx_1, gn_1)
        say("memit_single done")
        for gi, g in enumerate(grps20):
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.tile(np.array(g)[None, :], (len(it_g), 1))
            tx_s, gn_s, _ = lm.answer(it_g, edits={l: (D, K, ix_g) for l, (D, K) in single_by_l.items()}, batch=64)
            log_rec("memit_single_sum", g, tx_s, gn_s, grp_id=gi)
            ix_r = np.tile(np.array(g)[None, :], (len(itr), 1))
            tx_r, _, gm_r = lm.answer(itr, edits={l: (D, K, ix_r) for l, (D, K) in single_by_l.items()}, batch=64)
            log_col("memit_single_sum", f"memit_single_sum-g{gi}", tx_r, gm_r)
        del single_by_l, cap_w0, cap_f0
        clear()
        say("memit_single_sum done")
        # Thread 3 baseline: single_layer_t3 (L8, lam=0.001, alpha=2, beta=0, center=False, rho=0)
        C_neu8, _, _ = load_layer_stats(8)
        C0_8 = memit.build_preconditioner(C_neu8, None, beta=0.0, lam=0.001, inplace=True)
        L8 = memit.cholesky_factor(C0_8)
        del C0_8, C_neu8
        gc.collect()
        cw8 = lm.capture(w_all_E, [8], batch=64)
        cf8 = lm.capture(f_all_E, [8], batch=64)
        K8 = cw8[(8, "a")].reshape(n_E, m_ctx, -1).mean(1).astype(np.float64)
        z8 = np.stack([d_mu[8][(e["relation"], e["object"])] for e in E]).astype(np.float64)
        t3_D = (2.0 * (z8 - cf8[(8, "out")].astype(np.float64))).astype(np.float32)
        Z8 = memit.solve_with_chol(L8, K8)
        t3_K = (Z8 / (Z8 * K8).sum(1, keepdims=True)).astype(np.float32)
        del L8, cw8, cf8
        gc.collect()
        tx_t1, gn_t1, _ = lm.answer(it, edits={8: (t3_D, t3_K, ix1_all)}, batch=64)
        log_rec("single_layer_t3_single", list(range(n_E)), tx_t1, gn_t1)
        for gi, g in enumerate(grps20):
            N = len(g)
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.tile(np.array(g)[None, :], (len(it_g), 1))
            tx_s, gn_s, _ = lm.answer(it_g, edits={8: (t3_D, t3_K, ix_g)}, batch=64)
            log_rec("single_layer_t3_stack20_sum", g, tx_s, gn_s, grp_id=gi)
            ix_r = np.tile(np.array(g)[None, :], (len(itr), 1))
            tx_r, _, gm_r = lm.answer(itr, edits={8: (t3_D, t3_K, ix_r)}, batch=64)
            log_col("single_layer_t3_stack20_sum", f"t3_sum-g{gi}", tx_r, gm_r)
            Kj_g = np.linalg.solve(Z8[g] @ K8[g].T, Z8[g]).astype(np.float32)
            ix_j = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_j, gn_j, _ = lm.answer(it_g, edits={8: (t3_D[g], Kj_g, ix_j)}, batch=64)
            log_rec("single_layer_t3_stack20_joint", g, tx_j, gn_j, grp_id=gi)
            ix_rj = np.repeat(np.arange(N)[None, :], len(itr), 0)
            tx_rj, _, gm_rj = lm.answer(itr, edits={8: (t3_D[g], Kj_g, ix_rj)}, batch=64)
            log_col("single_layer_t3_stack20_joint", f"t3_joint-g{gi}", tx_rj, gm_rj)
        assert lm.weight_hash() == w0
    jsonl_write(PARTS / "raw_p2.jsonl", raw_rows)
    jsonl_write(PARTS / "col_p2.jsonl", col_rows)
    say("P2 DONE")

def run_p3():
    cfg, _, E, ft, _, grps5, _, wr, d_mu = _setup_s0()
    raw_rows, col_rows = [], []
    single_lays = cfg["layers"]
    M_s, l_end_s, m_ctx = len(single_lays), single_lays[-1], len(WRITE_CTX)
    rels_E = [e["relation"] for e in E]
    z_star_E = np.stack([d_mu[l_end_s][(e["relation"], e["object"])] for e in E]).astype(np.float64)
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J, it, it_by_e, itr, b_real_tx, ok_real = _prep_prompts(lm, E, ft)
        log_col, log_rec = _make_loggers(E, ft, J, wr, b_real_tx, ok_real, raw_rows, col_rows)
        st5_by_g = [{} for _ in grps5]
        flat5 = [(gi, pos, i) for gi, g in enumerate(grps5) for pos, i in enumerate(g)]
        w5_all = [lm.ids(fill(ctx, E[i]["name"]), E[i]["name"]) for _, _, i in flat5 for ctx in WRITE_CTX]
        f5_all = [lm.ids(fill("Fact: {X}", E[i]["name"]), E[i]["name"]) for _, _, i in flat5]
        w5_grp = np.array([gi for gi, _, _ in flat5 for _ in WRITE_CTX])
        f5_grp = np.array([gi for gi, _, _ in flat5])
        cw5_0 = cf5_0 = None
        for li_pos, l in enumerate(single_lays):
            clear()
            C_neu, C_bg, mu_bg = load_layer_stats(l)
            C0 = memit.build_preconditioner(C_neu, C_bg if cfg["beta"] > 0 else None, beta=cfg["beta"], lam=cfg["lam"], inplace=True)
            del C_bg
            L_chol = memit.cholesky_factor(C0)
            del C0, C_neu
            gc.collect()
            if cfg["mode"] == "static" or li_pos == 0:
                if li_pos == 0:
                    cw5_0 = lm.capture(w5_all, single_lays if cfg["mode"] == "static" else [l], batch=64)
                    cf5_0 = lm.capture(f5_all, [l_end_s], batch=64)
                cw5_l, cf5_l = cw5_0[(l, "a")], cf5_0[(l_end_s, "out")]
            else:
                cw5_l = np.zeros((len(w5_all), lm.dff), np.float32)
                cf5_l = np.zeros((len(f5_all), lm.d), np.float32)
                for gi, g in enumerate(grps5):
                    wm = np.where(w5_grp == gi)[0]
                    fm = np.where(f5_grp == gi)[0]
                    ix_w = np.repeat(np.arange(len(g))[None, :], len(wm), 0)
                    ix_f = np.repeat(np.arange(len(g))[None, :], len(fm), 0)
                    ed_g = st5_by_g[gi]
                    cw5_l[wm] = lm.capture([w5_all[k] for k in wm], [l], edits={ll: (D, K, ix_w) for ll, (D, K) in ed_g.items()}, batch=64)[(l, "a")]
                    cf5_l[fm] = lm.capture([f5_all[k] for k in fm], [l_end_s], edits={ll: (D, K, ix_f) for ll, (D, K) in ed_g.items()}, batch=64)[(l_end_s, "out")]
            for gi, g in enumerate(grps5):
                N = len(g)
                wm = np.where(w5_grp == gi)[0]
                fm = np.where(f5_grp == gi)[0]
                K_raw = cw5_l[wm].reshape(N, m_ctx, -1).mean(1).astype(np.float64)
                h_cur = cf5_l[fm].astype(np.float64)
                denom = M_s if cfg["mode"] == "static" else (M_s - li_pos)
                R_l = (cfg["alpha"] * (z_star_E[g] - h_cur) / denom).astype(np.float32)
                K_use = memit.center_keys(K_raw, [rels_E[i] for i in g], mu_bg if cfg["center"] else None)
                Z = memit.solve_with_chol(L_chol, K_use)
                K_eff, _ = memit.solve_dual_from_Z(Z, K_use, rho=cfg["rho"])
                st5_by_g[gi][l] = (R_l, K_eff)
            del L_chol
            gc.collect()
            say(f"stack5 layer {li_pos + 1}/{M_s} (L{l}) done")
        del cw5_0, cf5_0
        clear()
        for gi, g in enumerate(grps5):
            N = len(g)
            edits = st5_by_g[gi]
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_g, gn_g, _ = lm.answer(it_g, edits={l: (D, K, ix_g) for l, (D, K) in edits.items()}, batch=64)
            log_rec("memit_stack5", g, tx_g, gn_g, grp_id=gi)
            ix_r = np.repeat(np.arange(N)[None, :], len(itr), 0)
            tx_r, _, gm_r = lm.answer(itr, edits={l: (D, K, ix_r) for l, (D, K) in edits.items()}, batch=64)
            log_col("memit_stack5", f"memit_stack5-g{gi}", tx_r, gm_r)
        assert lm.weight_hash() == w0
    jsonl_write(PARTS / "raw_p3.jsonl", raw_rows)
    jsonl_write(PARTS / "col_p3.jsonl", col_rows)
    say("P3 DONE")

def run_merge():
    cfg, cfg_static, E, ft, grps20, _, at, _, _ = _setup_s0()
    raw_rows = [json.loads(l) for p in ("raw_p1.jsonl", "raw_p2.jsonl", "raw_p3.jsonl") if (PARTS / p).exists() for l in open(PARTS / p)]
    leak_rows = [json.loads(l) for l in open(PARTS / "leak_p1.jsonl")]
    col_rows = [json.loads(l) for p in ("col_p1.jsonl", "col_p2.jsonl", "col_p3.jsonl") if (PARTS / p).exists() for l in open(PARTS / p)]
    un_q0 = {int(k): v for k, v in json.load(open(PARTS / "un_q0.json")).items()}
    rb = json.load(open(PARTS / "real_base.json"))
    m1 = json.load(open(PARTS / "meta_p1.json"))

    jsonl_write(OUT / "raw.jsonl", raw_rows)
    jsonl_write(OUT / "leak.jsonl", leak_rows)
    jsonl_write(OUT / "collateral.jsonl", col_rows)

    def arm_stats(arm):
        rs = [x for x in raw_rows if x["arm"] == arm]
        if not rs:
            return None
        q0 = [x for x in rs if x["query"] == "q0"]
        pa = [x for x in rs if x["query"] != "q0"]
        return dict(
            n_q0=len(q0),
            q0=boot([x["hit"] for x in q0], [x["cluster"] for x in q0]),
            para=boot([x["hit"] for x in pa], [x["cluster"] for x in pa]),
            q0_start=round(100.0 * float(np.mean([x["hit_start"] for x in q0])), 1),
            para_start=round(100.0 * float(np.mean([x["hit_start"] for x in pa])), 1),
        )

    def instack_leak(arm):
        rs = [x for x in raw_rows if x["arm"] == arm and x["query"] == "q0"]
        if not rs:
            return None
        ent_hits, ent_base, pair_hits, pair_base, cl_e = [], [], [], [], []
        for x in rs:
            g = grps20[x["group"]]
            others = [E[j] for j in g if E[j]["id"] != x["id"] and E[j]["relation"] == x["relation"] and dis_golds(E[at[x["id"]]], E[j])]
            hs = [int(hit(x["got"], golds(o))) for o in others]
            hb = [int(hit(un_q0[at[x["id"]]], golds(o))) for o in others]
            ent_hits.append(int(any(hs)))
            ent_base.append(int(any(hb)))
            pair_hits.extend(hs)
            pair_base.extend(hb)
            cl_e.append(x["cluster"])
        return dict(
            ent_edited=round(100.0 * float(np.mean(ent_hits)), 2),
            ent_unedited=round(100.0 * float(np.mean(ent_base)), 2),
            ent_rise=boot(np.array(ent_hits) - np.array(ent_base), cl_e),
            pair_edited=round(100.0 * float(np.mean(pair_hits)), 2) if pair_hits else 0.0,
            pair_unedited=round(100.0 * float(np.mean(pair_base)), 2) if pair_base else 0.0,
            n_ent=len(ent_hits),
            n_pairs=len(pair_hits),
        )

    def heldout_leak(arm):
        ls = [x for x in leak_rows if x["arm"] == arm and x["kind"] == "heldout"]
        if not ls:
            return None
        return dict(
            edited=round(100.0 * float(np.mean([x["hit"] for x in ls])), 2),
            unedited=round(100.0 * float(np.mean([x["hit_unedited"] for x in ls])), 2),
            rise=boot([x["hit"] - x["hit_unedited"] for x in ls], [x["cluster"] for x in ls]),
            n_pairs=len(ls),
        )

    def col_summary(arm):
        cs = [x for x in col_rows if x["arm"] == arm]
        if not cs:
            return None
        by_g = collections.defaultdict(list)
        for x in cs:
            by_g[x["edit_id"]].append(x["hit_unedited"] - x["hit_edited"])
        dr = np.array([100.0 * np.mean(v) for v in by_g.values()])
        gtf = 100.0 * float(np.mean([(x["hit_unedited"] == 1 and x["hit_edited"] == 0) for x in cs]))
        gft = 100.0 * float(np.mean([(x["hit_unedited"] == 0 and x["hit_edited"] == 1) for x in cs]))
        same = [x["hit_unedited"] - x["hit_edited"] for x in cs if x["relation"] in T]
        oth = [x["hit_unedited"] - x["hit_edited"] for x in cs if x["relation"] not in T]
        tg = {" ".join(norm(e["object"])) for e in E}
        disj = [x["hit_unedited"] - x["hit_edited"] for x in cs if " ".join(norm(x["object"])) not in tg]
        return dict(
            mean=round(float(dr.mean()), 2),
            p95=round(float(np.percentile(dr, 95)), 2),
            worst=round(float(dr.max()), 2),
            gross_T_to_F=round(gtf, 2),
            gross_F_to_T=round(gft, 2),
            same_6_rels=round(100.0 * float(np.mean(same)), 2),
            other_10_rels=round(100.0 * float(np.mean(oth)), 2),
            object_disjoint=round(100.0 * float(np.mean(disj)), 2),
            n_rows=len(cs),
        )

    arms_out = {a: arm_stats(a) for a in sorted({x["arm"] for x in raw_rows})}
    m20, m20r = arms_out["memit_stack20"], arms_out["memit_stack20_real_weights"]
    lk_h20, lk_i20 = heldout_leak("memit_stack20"), instack_leak("memit_stack20")
    col_20 = col_summary("memit_stack20")
    ctrls = ("unmodified", "stack20_random_value", "stack20_wrong_entity")
    id_sets = [set(x["id"] for x in raw_rows if x["arm"] == a and x["query"] == "q0") for a in ("memit_stack20",) + ctrls]
    common_ids = sorted(set.intersection(*id_sets))
    by = {}
    for a in ("memit_stack20",) + ctrls:
        m = {x["id"]: x for x in raw_rows if x["arm"] == a and x["query"] == "q0"}
        rs = [m[cid] for cid in common_ids]
        by[a] = np.array([x["hit"] for x in rs], float)
        cl = np.array([x["cluster"] for x in rs])
    u, iv = np.unique(cl, return_inverse=True)
    c = np.bincount(iv)
    X = np.stack([np.bincount(iv, by[a]) for a in ("memit_stack20",) + ctrls])
    w = np.random.default_rng(0).integers(0, len(u), (10000, len(u)))
    f = X[:, w].sum(2) / c[w].sum(1)
    pt = X.sum(1) / c.sum()
    mq0 = [round(float(v), 1) for v in (100.0 * (pt[0] - pt[1:].max()), *np.percentile(100.0 * (f[0] - f[1:].max(0)), [2.5, 97.5]))]
    ctrl_best = max(arms_out[a]["q0"][0] for a in ctrls)
    swap_rs = [x for x in raw_rows if x["arm"] == "stack20_wrong_value_swap"]
    follows_swap = round(100.0 * float(np.mean([x["hit_other"] for x in swap_rs])), 2)
    conds = dict(
        q0_ge_60=bool(m20["q0"][0] >= 60.0 and m20r["q0"][0] >= 60.0),
        leak_heldout_lt_3=bool(lk_h20["edited"] < 3.0),
        leak_instack_lt_3=bool(lk_i20["ent_edited"] < 3.0),
        collateral_lt_3=bool(col_20["mean"] < 3.0),
        margin_ci_gt_0=bool(mq0[1] > 0.0 and m20["q0"][0] > ctrl_best),
    )
    verdict = dict(
        GATE=all(conds.values()),
        conditions=conds,
        locked=cfg,
        locked_static=cfg_static,
        arms=arms_out,
        leak_heldout_stack20=lk_h20,
        leak_instack_stack20=lk_i20,
        leak_heldout_static=heldout_leak("memit_static_stack20"),
        leak_instack_static=instack_leak("memit_static_stack20"),
        collateral={a: col_summary(a) for a in sorted({x["arm"] for x in col_rows})},
        margin_q0_vs_ctrls=mq0,
        follows_other_value_swap=follows_swap,
        real_weight_grade_mismatches=m1["real_weight_mismatches"],
        diag_stack20=m1["diag_stack20"],
        unedited_real_acc=round(100.0 * float(rb["acc"]), 2),
        phi_weights_unchanged=True,
    )
    json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1)
    print(json.dumps(verdict, indent=1))

if __name__ == "__main__":
    dict(p1=run_p1, p2=run_p2, p3=run_p3, merge=run_merge)[sys.argv[1]]()
