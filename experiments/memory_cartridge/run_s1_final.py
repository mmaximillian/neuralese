"""Stage 1 single-pass s1 runner (split cleanly into qs1 -> ps1_a -> ps1_b -> merge, each <=7m GPU, <15GB peak).
Exact locked config from dev (results_stage1/locked.json) + all 416 frozen map hashes checked before opening s1.
Includes exact head-to-head Thread 3 baseline (t3_baseline) on fresh s1, matched-alpha hybrids (alpha=3.0),
dense fp32 real-weight checks, leak, collateral, stack5, stack20, single_sum, and causal value swap."""
import collections, gc, json, sys
import numpy as np
import mlx.core as mx
from common import *
from engine import *
import memit
from stage0 import make_groups, jsonl_write, ask, dis_golds, leak_pairs_for_groups, single_leak_pairs
from stage1 import (
    OUT, MAPS, DATA, S0_STATS, CONTROLS, load_phi_stats, load_phi_donor_mu,
    load_map, apply_map, map_key_phi, write_qwen, cos_mean, rand_like, rotation_mat,
)

PARTS = OUT / "parts_s1"

def check_frozen_s1():
    j = json.load(open(OUT / "maps_sha256.json"))
    for f, h in j.items():
        assert fsha(MAPS / f) == h, f"map tampered: {f}"
    lk = json.load(open(OUT / "locked.json"))
    assert lk["maps_sha256"] == j, "locked.json maps_sha256 mismatch"
    return lk["locked"]

def save_code_hashes():
    hashes = {fn: fsha(H / fn) for fn in ("SPEC.md", "splits.json", "common.py", "engine.py", "memit.py", "stage0.py", "stage1.py", "run_s1_final.py")}
    hashes["locked.json"] = fsha(OUT / "locked.json")
    hashes["maps_sha256.json"] = fsha(OUT / "maps_sha256.json")
    (OUT / "code_hashes_stage1.txt").write_text("\n".join(f"{v}  {k}" for k, v in hashes.items()) + "\n")

def _apply_mid_file(lm, fn, W_q, ql, pl):
    z = np.load(MAPS / fn)
    M = dict(W=z["W"], mx=z["mx"], my=z["my"])
    x = W_q[f"mid{ql}"]
    N, mc, _ = x.shape
    z_np = apply_map(M, x.reshape(-1, x.shape[-1])).reshape(N, mc, -1)
    ly = lm.layers[pl]
    dt = ly.post_attention_layernorm.weight.dtype
    a = lm.inner(ly.mlp, ly.post_attention_layernorm(mx.array(z_np.astype(np.float32)).astype(dt))).astype(mx.float32).mean(1)
    mx.eval(a)
    return np.array(a, dtype=np.float64)

def _prep_phi_vecs(lm, b, E, W_q, d_mu_phi):
    """Build transferred, t3_baseline, and phi_own keys & deltas. Zero s1 names/donors seen by Phi for transferred/t3."""
    ql, pl = b["q_win"][0], b["p_win"][0]
    alpha, lam, rho = float(b["alpha"]), float(b["lam"]), float(b["rho"])
    rels = [e["relation"] for e in E]
    n_E = len(E)

    # Transferred (bg_delta_r10 key + prose_only rotation value, center=True, beta=0, lam=0.01, rho=0.1, alpha=3.0)
    k_tr_raw = _apply_mid_file(lm, f"map_mid_q{ql}_p{pl}_{b['key_map']}.npz", W_q, ql, pl)
    v_tr = (alpha * apply_map(load_map("out", ql, pl, b["v_corpus"], b["v_kind"]), W_q[f"v{ql}"], linear=True)).astype(np.float32)

    # Thread 3 exact baseline (prose_only/rotation key & value, center=False, beta=0, lam=0.001, rho=0.0, alpha=4.0)
    k_t3_raw = map_key_phi(lm, W_q, ql, pl, "prose_only", "rotation", "mid").astype(np.float64)
    v_t3 = (4.0 * apply_map(load_map("out", ql, pl, "prose_only", "rotation"), W_q[f"v{ql}"], linear=True)).astype(np.float32)

    # Phi own (for ceiling, matched-alpha hybrids, and cosine diagnostics)
    w_s1 = [lm.ids(fill(c, e["name"]), e["name"]) for e in E for c in WRITE_CTX]
    f_s1 = [lm.ids(fill("Fact: {X}", e["name"]), e["name"]) for e in E]
    cap_w = lm.capture(w_s1, [pl], batch=64)
    cap_f = lm.capture(f_s1, [pl], batch=64)
    k_own_raw = cap_w[(pl, "a")].reshape(n_E, len(WRITE_CTX), -1).mean(1).astype(np.float64)
    h0_own = cap_f[(pl, "out")].astype(np.float64)
    z_star = np.stack([d_mu_phi[pl][(e["relation"], e["object"])] for e in E]).astype(np.float64)
    v_own = (alpha * (z_star - h0_own)).astype(np.float32)
    del cap_w, cap_f; clear()

    # Whiten transferred & phi_own at lam=0.01, center=True
    C_neu, _, mu_bg = load_phi_stats(pl)
    C0 = memit.build_preconditioner(C_neu, None, beta=0.0, lam=lam, inplace=True)
    L_ch = memit.cholesky_factor(C0)
    del C0; gc.collect()
    kc_tr = memit.center_keys(k_tr_raw, rels, mu_bg)
    kc_own = memit.center_keys(k_own_raw, rels, mu_bg)
    Z_tr = memit.solve_with_chol(L_ch, kc_tr)
    Z_own = memit.solve_with_chol(L_ch, kc_own)
    del L_ch; gc.collect()
    K1_tr = (Z_tr / ((Z_tr * kc_tr).sum(1, keepdims=True) * (1.0 + rho))).astype(np.float32)
    K1_own = (Z_own / ((Z_own * kc_own).sum(1, keepdims=True) * (1.0 + rho))).astype(np.float32)
    mu_mat = np.stack([mu_bg[r] for r in rels]).astype(np.float64)
    max_mu_proj = float(np.abs((mu_mat * K1_tr).sum(1)).max())

    # Whiten t3_baseline at lam=0.001, center=False, rho=0.0 (Thread 3 exact!)
    C0_t3 = memit.build_preconditioner(C_neu, None, beta=0.0, lam=0.001, inplace=True)
    del C_neu
    L_t3 = memit.cholesky_factor(C0_t3)
    del C0_t3; gc.collect()
    Z_t3 = memit.solve_with_chol(L_t3, k_t3_raw)
    Zo_t3 = memit.solve_with_chol(L_t3, k_own_raw)
    del L_t3; gc.collect()
    K1_t3 = (Z_t3 / (Z_t3 * k_t3_raw).sum(1, keepdims=True)).astype(np.float32)
    Ko_t3 = (Zo_t3 / (Zo_t3 * k_own_raw).sum(1, keepdims=True)).astype(np.float32)

    align = dict(
        wcos_transferred=round(cos_mean(K1_tr, K1_own), 4),
        wcos_t3_baseline=round(cos_mean(K1_t3, Ko_t3), 4),
        raw_cos_transferred=round(cos_mean(k_tr_raw, k_own_raw), 4),
        ctr_cos_transferred=round(cos_mean(kc_tr, kc_own), 4),
        raw_cos_t3_baseline=round(cos_mean(k_t3_raw, k_own_raw), 4),
        max_mu_bg_proj=round(max_mu_proj, 5),
    )
    say("KEY ALIGNMENT (s1):", align)
    return dict(
        pl=pl, ql=ql,
        K1_tr=K1_tr, Z_tr=Z_tr.astype(np.float32), kc_tr=kc_tr.astype(np.float32), v_tr=v_tr,
        K1_own=K1_own, Z_own=Z_own.astype(np.float32), kc_own=kc_own.astype(np.float32), v_own=v_own,
        K1_t3=K1_t3, v_t3=v_t3, align=align,
    )

def run_qs1():
    b = check_frozen_s1()
    E, B, F, don = load_data("s1")
    assert len(E) == 140
    ql = b["q_win"][0]
    with gpu(max_minutes=14.0):
        lm = LM(QWEN_ID)
        w0 = lm.weight_hash()
        W = write_qwen(lm, E, don, [ql])
        np.savez(DATA / "q_s1_final.npz", **W)
        # Quick diagnostic check in Qwen (zero tuning)
        J = ask(lm, E)
        it = [lm.ids(p, E[i]["name"]) for i, _, p in J]
        ix = np.array([i for i, _, _ in J])
        tx0 = lm.answer(it, batch=32)[0]
        K = W[f"a{ql}"].astype(np.float64)
        Kn = (K / np.maximum((K ** 2).sum(1, keepdims=True), 1e-12)).astype(np.float32)
        tx1 = lm.answer(it, edits={ql: ((2.0 * W[f"v{ql}"]).astype(np.float32), Kn, ix[:, None])}, batch=32)[0]
        h0 = np.array([hit(t, golds(E[i])) for (i, _, _), t in zip(J, tx0)], int).reshape(len(E), 4)
        h1 = np.array([hit(t, golds(E[i])) for (i, _, _), t in zip(J, tx1)], int).reshape(len(E), 4)
        res = dict(unmodified=[round(100*h0[:,0].mean(),1), round(100*h0[:,1:].mean(),1)],
                   qwen_diag=[round(100*h1[:,0].mean(),1), round(100*h1[:,1:].mean(),1)], q_layer=ql)
        json.dump(res, open(OUT / "qwen_s1_diag.json", "w"), indent=1)
        say("qwen_s1_diag:", res)
        assert lm.weight_hash() == w0
    say("QS1 DONE")

def run_ps1_a():
    PARTS.mkdir(parents=True, exist_ok=True)
    b = check_frozen_s1()
    save_code_hashes()
    E, B, F, don = load_data("s1")
    ft = [f for f in F if f["split"] == "test"]
    at = {e["id"]: i for i, e in enumerate(E)}
    wr = np.array([at[e["wrong_id"]] for e in E])
    n_E, nf = len(E), len(ft)
    W_q = np.load(DATA / "q_s1_final.npz")
    d_mu_phi = load_phi_donor_mu()
    raw_rows, leak_rows, col_rows = [], [], []
    with gpu(max_minutes=14.0):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J = ask(lm, E)
        it = [lm.ids(p, E[i]["name"]) for i, _, p in J]
        it_by_e = [it[4 * i:4 * i + 4] for i in range(n_E)]
        ix1 = np.repeat(np.arange(n_E), 4)[:, None]
        itr = [lm.ids(realq(f), f["subject"]) for f in ft]
        b_real_tx = lm.answer(itr, batch=64)[0]
        ok_real = np.array([hit(t, golds(f), True) for t, f in zip(b_real_tx, ft)], int)
        json.dump(dict(txt=b_real_tx, hit=ok_real.tolist(), acc=float(ok_real.mean())), open(PARTS / "real_base.json", "w"))
        say("s1 real_test unedited acc:", round(100.0 * ok_real.mean(), 2))

        vecs = _prep_phi_vecs(lm, b, E, W_q, d_mu_phi)
        pl = vecs["pl"]
        np.savez(PARTS / "s1_vecs.npz",
                 K1_tr=vecs["K1_tr"], Z_tr=vecs["Z_tr"], kc_tr=vecs["kc_tr"], v_tr=vecs["v_tr"],
                 K1_own=vecs["K1_own"], Z_own=vecs["Z_own"], kc_own=vecs["kc_own"], v_own=vecs["v_own"],
                 K1_t3=vecs["K1_t3"], v_t3=vecs["v_t3"])
        json.dump(vecs["align"], open(OUT / "key_alignment.json", "w"), indent=1)

        def log_rec(arm, e_indices, tx, gn, other_idx_map=None, prompt_indices=None):
            for pos, i in enumerate(e_indices):
                e = E[i]
                pi = prompt_indices[pos] if prompt_indices is not None else i
                oi = other_idx_map[i] if other_idx_map is not None else wr[i]
                w = E[oi]
                for q_i, q in enumerate(QS):
                    t, g = tx[4 * pos + q_i], gn[4 * pos + q_i]
                    raw_rows.append(dict(arm=arm, group=None, id=e["id"], asked_id=E[pi]["id"], name=e["name"],
                                         relation=e["relation"], cluster=e["cluster"], query=q, prompt=J[4 * pi + q_i][2],
                                         want=e["object"], golds=golds(e), other_value=w["object"], other_golds=golds(w),
                                         got=t, gain=round(float(g), 4), hit=int(hit(t, golds(e))),
                                         hit_start=int(hit(t, golds(e), True)), hit_other=int(hit(t, golds(w)))))

        tx_un, gn_un, _ = lm.answer(it, batch=64)
        log_rec("unmodified", list(range(n_E)), tx_un, gn_un)
        un_q0 = {i: tx_un[4 * i] for i in range(n_E)}
        json.dump(un_q0, open(PARTS / "un_q0.json", "w"))
        told_it = [lm.ids(fill(T[E[i]["relation"]]["told"], E[i]["name"], E[i]["object"]) + "\n" + p, E[i]["name"]) for i, _, p in J]
        tx_en, gn_en, _ = lm.answer(told_it, batch=64)
        log_rec("english_explanation", list(range(n_E)), tx_en, gn_en)

        rot_d, rot_k = rotation_mat(lm.d, 21), rotation_mat(lm.dff, 22)
        D_tr, K_tr, D_own, K_own = vecs["v_tr"], vecs["K1_tr"], vecs["v_own"], vecs["K1_own"]
        arms = dict(
            transferred={pl: (D_tr, K_tr, ix1)},
            t3_baseline={pl: (vecs["v_t3"], vecs["K1_t3"], ix1)},
            random_rotated={pl: (D_tr @ rot_d, K_tr @ rot_k, ix1)},
            random_value_true_key={pl: (rand_like(D_tr, 7), K_tr, ix1)},
            wrong_entity={pl: (D_tr, K_tr, wr[ix1])},
            true_key_wrong_value={pl: (D_tr[wr], K_tr, ix1)},
            qwen_key_phi_value={pl: (D_own, K_tr, ix1)},     # matched alpha=3.0!
            phi_key_qwen_value={pl: (D_tr, K_own, ix1)},     # matched alpha=3.0!
            phi_own={pl: (D_own, K_own, ix1)},
        )
        for arm, ed in arms.items():
            tx, gn, _ = lm.answer(it, edits=ed, batch=64)
            log_rec(arm, list(range(n_E)), tx, gn, prompt_indices=wr.tolist() if arm == "wrong_entity" else None)
            h = np.array([hit(t, golds(E[i])) for (i, _, _), t in zip(J, tx)], int).reshape(n_E, 4)
            say(f"{arm:24s} -> q0={100*h[:,0].mean():5.1f} para={100*h[:,1:].mean():5.1f} g_q0={gn.reshape(n_E,4)[:,0].mean():.3f}")

        # Real float32 dense weight check across ALL 140 entities for transferred!
        mm_single = 0
        ref_tr = {(x["id"], x["query"]): x["got"] for x in raw_rows if x["arm"] == "transferred"}
        for i in range(n_E):
            dW = {pl: memit.dense_delta_W(D_tr[i:i+1], K_tr[i:i+1])}
            tx_d = lm.answer_dense_multi(it_by_e[i], dW, batch=64)
            log_rec("transferred_real_weights", [i], tx_d, np.zeros(4))
            mm_single += sum(hit(ref_tr[(E[i]["id"], q)], golds(E[i])) != hit(tx_d[qi], golds(E[i])) for qi, q in enumerate(QS))
        say(f"transferred_real_weights mismatches (ALL 140 ents / 560 prompts): {mm_single}/560")
        json.dump(dict(single_mismatches_560=mm_single), open(PARTS / "meta_a.json", "w"), indent=1)

        # Leak (single): BOTH transferred AND t3_baseline on exact same 420 pairs!
        lp1 = single_leak_pairs(E, k_per=3, seed=11)
        it_l1 = [it_by_e[j][0] for _, j in lp1]
        ix_l1 = np.array([i for i, _ in lp1])[:, None]
        for arm, D_a, K_a in [("transferred", D_tr, K_tr), ("t3_baseline", vecs["v_t3"], vecs["K1_t3"])]:
            tx_l, gn_l, _ = lm.answer(it_l1, edits={pl: (D_a, K_a, ix_l1)}, batch=64)
            for t, gv, (i, j) in zip(tx_l, gn_l, lp1):
                leak_rows.append(dict(arm=arm, kind="single", group=None, id=E[i]["id"], asked=E[j]["id"],
                                      relation=E[i]["relation"], cluster=E[i]["cluster"], prompt=J[4 * j][2],
                                      golds=golds(E[i]), got=t, got_unedited=un_q0[j], gain=round(float(gv), 4),
                                      hit=int(hit(t, golds(E[i]))), hit_unedited=int(hit(un_q0[j], golds(E[i])))))
        say("single leaks (transferred & t3_baseline) done")

        # Collateral (single): all 140 transferred edits x 100 real_test facts = 14,000 rows
        for st_i in range(0, n_E, 35):
            es = list(range(st_i, min(n_E, st_i + 35)))
            ix_c = np.repeat(np.array(es), nf)[:, None]
            tx_c, _, gm_c = lm.answer(itr * len(es), edits={pl: (D_tr, K_tr, ix_c)}, batch=64)
            for k, (t, gm) in enumerate(zip(tx_c, gm_c)):
                ei, fi = es[k // nf], k % nf
                f = ft[fi]
                col_rows.append(dict(arm="transferred", edit_id=E[ei]["id"], real_id=f["id"], relation=f["relation"],
                                     object=f["object"], prompt=realq(f), golds=golds(f), got_unedited=b_real_tx[fi],
                                     got_edited=t, max_gain=round(float(gm), 4),
                                     hit_unedited=int(ok_real[fi]), hit_edited=int(hit(t, golds(f), True))))
        assert lm.weight_hash() == w0
    jsonl_write(PARTS / "raw_a.jsonl", raw_rows)
    jsonl_write(PARTS / "leak_a.jsonl", leak_rows)
    jsonl_write(PARTS / "col_a.jsonl", col_rows)
    say("PS1_A DONE")

def run_ps1_b():
    b = check_frozen_s1()
    E, B, F, don = load_data("s1")
    ft = [f for f in F if f["split"] == "test"]
    grps20 = make_groups(E, sz=20, seed=5)
    grps5 = make_groups(E, sz=5, seed=5)
    at = {e["id"]: i for i, e in enumerate(E)}
    wr = np.array([at[e["wrong_id"]] for e in E])
    n_E, nf = len(E), len(ft)
    pl, rho = b["p_win"][0], float(b["rho"])
    vs = np.load(PARTS / "s1_vecs.npz")
    rb = json.load(open(PARTS / "real_base.json"))
    b_real_tx, ok_real = rb["txt"], np.array(rb["hit"], int)
    un_q0 = {int(k): v for k, v in json.load(open(PARTS / "un_q0.json")).items()}
    raw_rows, leak_rows, col_rows = [], [], []
    with gpu(max_minutes=14.0):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J = ask(lm, E)
        it = [lm.ids(p, E[i]["name"]) for i, _, p in J]
        it_by_e = [it[4 * i:4 * i + 4] for i in range(n_E)]
        itr = [lm.ids(realq(f), f["subject"]) for f in ft]

        def log_col(arm, label, tx_r, gm_r):
            for j, (t, g) in enumerate(zip(tx_r, gm_r)):
                f = ft[j]
                col_rows.append(dict(arm=arm, edit_id=label, real_id=f["id"], relation=f["relation"], object=f["object"],
                                     prompt=realq(f), golds=golds(f), got_unedited=b_real_tx[j], got_edited=t,
                                     max_gain=round(float(g), 4), hit_unedited=int(ok_real[j]), hit_edited=int(hit(t, golds(f), True))))

        def log_rec(arm, g, tx, gn, gi):
            for pos, i in enumerate(g):
                e, w = E[i], E[wr[i]]
                for q_i, q in enumerate(QS):
                    t, gv = tx[4 * pos + q_i], gn[4 * pos + q_i]
                    raw_rows.append(dict(arm=arm, group=gi, id=e["id"], asked_id=e["id"], name=e["name"], relation=e["relation"],
                                         cluster=e["cluster"], query=q, prompt=J[4 * i + q_i][2], want=e["object"],
                                         golds=golds(e), other_value=w["object"], other_golds=golds(w), got=t,
                                         gain=round(float(gv), 4), hit=int(hit(t, golds(e))),
                                         hit_start=int(hit(t, golds(e), True)), hit_other=int(hit(t, golds(w)))))

        lp20 = leak_pairs_for_groups(E, grps20, k_per=3, seed=11)
        mism_st20 = []
        for gi, g in enumerate(grps20):
            N = len(g)
            Es = [E[i] for i in g]
            Ke, _ = memit.solve_dual_from_Z(vs["Z_tr"][g], vs["kc_tr"][g], rho=rho)
            Ko, _ = memit.solve_dual_from_Z(vs["Z_own"][g], vs["kc_own"][g], rho=rho)
            D_g, Do_g = vs["v_tr"][g], vs["v_own"][g]
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_g, gn_g, _ = lm.answer(it_g, edits={pl: (D_g, Ke, ix_g)}, batch=64)
            log_rec("transferred_stack20", g, tx_g, gn_g, gi)
            tx_d = lm.answer_dense_multi(it_g, {pl: memit.dense_delta_W(D_g, Ke)}, batch=64)
            log_rec("transferred_stack20_real_weights", g, tx_d, np.zeros(len(it_g)), gi)
            mism_st20.append(int(sum(hit(x, golds(Es[k // 4])) != hit(y, golds(Es[k // 4])) for k, (x, y) in enumerate(zip(tx_g, tx_d)))))
            lps = [x for x in lp20 if x[0] == gi]
            tx_l, gn_l, _ = lm.answer([it_by_e[j][0] for _, _, j in lps], edits={pl: (D_g, Ke, np.repeat(np.arange(N)[None, :], len(lps), 0))}, batch=64)
            for t, gv, (_, i, j) in zip(tx_l, gn_l, lps):
                leak_rows.append(dict(arm="transferred_stack20", kind="heldout", group=gi, id=E[i]["id"], asked=E[j]["id"],
                                      relation=E[i]["relation"], cluster=E[i]["cluster"], prompt=J[4 * j][2],
                                      golds=golds(E[i]), got=t, got_unedited=un_q0[j], gain=round(float(gv), 4),
                                      hit=int(hit(t, golds(E[i]))), hit_unedited=int(hit(un_q0[j], golds(E[i])))))
            ix_r = np.repeat(np.arange(N)[None, :], nf, 0)
            tx_r, _, gm_r = lm.answer(itr, edits={pl: (D_g, Ke, ix_r)}, batch=64)
            log_col("transferred_stack20", f"tr_st20-g{gi}", tx_r, gm_r)
            # Plain sum (no joint solve)
            ix_s = np.tile(np.array(g)[None, :], (len(it_g), 1))
            tx_s, gn_s, _ = lm.answer(it_g, edits={pl: (vs["v_tr"], vs["K1_tr"], ix_s)}, batch=64)
            log_rec("transferred_single_sum", g, tx_s, gn_s, gi)
            ix_sr = np.tile(np.array(g)[None, :], (nf, 1))
            tx_sr, _, gm_sr = lm.answer(itr, edits={pl: (vs["v_tr"], vs["K1_tr"], ix_sr)}, batch=64)
            log_col("transferred_single_sum", f"tr_sum-g{gi}", tx_sr, gm_sr)
            # Phi own stack20 ceiling
            tx_o, gn_o, _ = lm.answer(it_g, edits={pl: (Do_g, Ko, ix_g)}, batch=64)
            log_rec("phi_own_stack20", g, tx_o, gn_o, gi)
            tx_or, _, gm_or = lm.answer(itr, edits={pl: (Do_g, Ko, ix_r)}, batch=64)
            log_col("phi_own_stack20", f"phi_own_st20-g{gi}", tx_or, gm_or)
        for gi, g in enumerate(grps5):
            N = len(g)
            Ke, _ = memit.solve_dual_from_Z(vs["Z_tr"][g], vs["kc_tr"][g], rho=rho)
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_g, gn_g, _ = lm.answer(it_g, edits={pl: (vs["v_tr"][g], Ke, ix_g)}, batch=64)
            log_rec("transferred_stack5", g, tx_g, gn_g, gi)
            tx_r, _, gm_r = lm.answer(itr, edits={pl: (vs["v_tr"][g], Ke, np.repeat(np.arange(N)[None, :], nf, 0))}, batch=64)
            log_col("transferred_stack5", f"tr_st5-g{gi}", tx_r, gm_r)
        assert lm.weight_hash() == w0
    jsonl_write(PARTS / "raw_b.jsonl", raw_rows)
    jsonl_write(PARTS / "leak_b.jsonl", leak_rows)
    jsonl_write(PARTS / "col_b.jsonl", col_rows)
    json.dump(dict(stack20_mismatches=mism_st20), open(PARTS / "meta_b.json", "w"), indent=1)
    say("PS1_B DONE")

def run_merge():
    b = check_frozen_s1()
    E, B, F, don = load_data("s1")
    grps20 = make_groups(E, sz=20, seed=5)
    at = {e["id"]: i for i, e in enumerate(E)}
    raw_rows = [json.loads(l) for p in ("raw_a.jsonl", "raw_b.jsonl") for l in open(PARTS / p)]
    leak_rows = [json.loads(l) for p in ("leak_a.jsonl", "leak_b.jsonl") for l in open(PARTS / p)]
    col_rows = [json.loads(l) for p in ("col_a.jsonl", "col_b.jsonl") for l in open(PARTS / p)]
    un_q0 = {int(k): v for k, v in json.load(open(PARTS / "un_q0.json")).items()}
    rb = json.load(open(PARTS / "real_base.json"))
    ma = json.load(open(PARTS / "meta_a.json"))
    mb = json.load(open(PARTS / "meta_b.json"))
    align = json.load(open(OUT / "key_alignment.json"))

    jsonl_write(OUT / "raw.jsonl", raw_rows)
    jsonl_write(OUT / "leak.jsonl", leak_rows)
    jsonl_write(OUT / "collateral.jsonl", col_rows)

    def arm_stats(arm):
        rs = [x for x in raw_rows if x["arm"] == arm]
        q0 = [x for x in rs if x["query"] == "q0"]
        pa = [x for x in rs if x["query"] != "q0"]
        return dict(n_q0=len(q0), q0=boot([x["hit"] for x in q0], [x["cluster"] for x in q0]),
                    para=boot([x["hit"] for x in pa], [x["cluster"] for x in pa]),
                    q0_start=round(100.0 * float(np.mean([x["hit_start"] for x in q0])), 1),
                    para_start=round(100.0 * float(np.mean([x["hit_start"] for x in pa])), 1),
                    mean_gain_q0=round(float(np.mean([x["gain"] for x in q0])), 4))

    def leak_stats(arm):
        ls = [x for x in leak_rows if x["arm"] == arm]
        if not ls: return None
        return dict(edited=round(100.0 * float(np.mean([x["hit"] for x in ls])), 2),
                    unedited=round(100.0 * float(np.mean([x["hit_unedited"] for x in ls])), 2),
                    rise=boot([x["hit"] - x["hit_unedited"] for x in ls], [x["cluster"] for x in ls]),
                    mean_gain=round(float(np.mean([x["gain"] for x in ls])), 4),
                    n_pairs=len(ls))

    def same_edit_spec(arm):
        q0m = {x["id"]: x for x in raw_rows if x["arm"] == arm and x["query"] == "q0"}
        by_id = collections.defaultdict(list)
        for x in leak_rows:
            if x["arm"] == arm: by_id[x["id"]].append(x)
        diffs, strict, cl, own_when = [], 0, [], []
        for eid, qx in sorted(q0m.items()):
            lks = by_id[eid]
            oth = float(np.mean([x["hit"] for x in lks]))
            diffs.append(qx["hit"] - oth)
            strict += int(qx["hit"] == 1 and all(x["hit"] == 0 for x in lks))
            cl.append(qx["cluster"])
            if qx["hit"] == 1: own_when.extend([x["hit"] for x in lks])
        return dict(own_minus_other=boot(diffs, cl), strict_hits=strict, strict_pct=round(100.0 * strict / len(q0m), 1),
                    leak_given_own1=round(100.0 * float(np.mean(own_when)), 1) if own_when else 0.0)

    def instack_leak(arm):
        rs = [x for x in raw_rows if x["arm"] == arm and x["query"] == "q0"]
        eh, eb, cl = [], [], []
        for x in rs:
            g = grps20[x["group"]]
            others = [E[j] for j in g if E[j]["id"] != x["id"] and E[j]["relation"] == x["relation"] and dis_golds(E[at[x["id"]]], E[j])]
            eh.append(int(any(hit(x["got"], golds(o)) for o in others)))
            eb.append(int(any(hit(un_q0[at[x["id"]]], golds(o)) for o in others)))
            cl.append(x["cluster"])
        return dict(ent_edited=round(100.0 * float(np.mean(eh)), 2), ent_unedited=round(100.0 * float(np.mean(eb)), 2),
                    ent_rise=boot(np.array(eh) - np.array(eb), cl), n_ent=len(eh))

    def col_stats(arm):
        cs = [x for x in col_rows if x["arm"] == arm]
        by_e = collections.defaultdict(list)
        for x in cs: by_e[x["edit_id"]].append(x["hit_unedited"] - x["hit_edited"])
        dr = np.array([100.0 * np.mean(v) for v in by_e.values()])
        gtf = 100.0 * float(np.mean([(x["hit_unedited"] == 1 and x["hit_edited"] == 0) for x in cs]))
        gft = 100.0 * float(np.mean([(x["hit_unedited"] == 0 and x["hit_edited"] == 1) for x in cs]))
        return dict(mean=round(float(dr.mean()), 2), p95=round(float(np.percentile(dr, 95)), 2),
                    worst=round(float(dr.max()), 2), gross_T_to_F=round(gtf, 2), gross_F_to_T=round(gft, 2), n_rows=len(cs))

    def margin_vs_ctrls(arm, is_q0):
        cands = (arm,) + CONTROLS
        by = {}
        for a in cands:
            rs = sorted([x for x in raw_rows if x["arm"] == a and (x["query"] == "q0") == is_q0], key=lambda x: (x["id"], x["query"]))
            by[a] = np.array([x["hit"] for x in rs], float)
            cl = np.array([x["cluster"] for x in rs])
        u, iv = np.unique(cl, return_inverse=True)
        c = np.bincount(iv)
        X = np.stack([np.bincount(iv, by[a]) for a in cands])
        w = np.random.default_rng(0).integers(0, len(u), (10000, len(u)))
        f = X[:, w].sum(2) / c[w].sum(1)
        pt = X.sum(1) / c.sum()
        return [round(float(v), 1) for v in (100.0 * (pt[0] - pt[1:].max()), *np.percentile(100.0 * (f[0] - f[1:].max(0)), [2.5, 97.5]))]

    arms_out = {a: arm_stats(a) for a in sorted({x["arm"] for x in raw_rows})}
    mq0, mp = margin_vs_ctrls("transferred", True), margin_vs_ctrls("transferred", False)
    lk1, lk_t3 = leak_stats("transferred"), leak_stats("t3_baseline")
    lk20, lki20 = leak_stats("transferred_stack20"), instack_leak("transferred_stack20")
    col1, col20 = col_stats("transferred"), col_stats("transferred_stack20")
    swap_rs = [x for x in raw_rows if x["arm"] == "true_key_wrong_value"]
    follows_swap = round(100.0 * float(np.mean([x["hit_other"] for x in swap_rs])), 2)
    follows_swap_q0 = round(100.0 * float(np.mean([x["hit_other"] for x in swap_rs if x["query"] == "q0"])), 2)
    transfer_conds = dict(
        q0_margin_ge_30=bool(mq0[0] >= 30.0 and mq0[1] > 0.0),
        para_margin_ge_20=bool(mp[0] >= 20.0 and mp[1] > 0.0),
        col1_mean_lt_5=bool(col1["mean"] < 5.0),
        col1_p95_lt_10=bool(col1["p95"] < 10.0),
    )
    transfer = all(transfer_conds.values())
    tr1_q0, tr20_q0 = arms_out["transferred"]["q0"][0], arms_out["transferred_stack20"]["q0"][0]
    stacks = bool(transfer and tr20_q0 >= 50.0 and tr20_q0 >= 0.8 * tr1_q0 and lk20["edited"] < 5.0 and lki20["ent_edited"] < 5.0 and col20["mean"] < 5.0)
    per_rel = {a: {rel: round(100.0 * float(np.mean([x["hit"] for x in raw_rows if x["arm"] == a and x["query"] == "q0" and x["relation"] == rel])), 1) for rel in sorted(T)}
               for a in ("transferred", "t3_baseline", "transferred_stack20", "phi_own", "phi_own_stack20", "english_explanation")}
    verdict = dict(
        TRANSFER=transfer,
        NAME_SPECIFIC=bool(lk1["rise"][0] < 5.0),
        NAME_SPECIFIC_STRICT_LT3=bool(lk1["edited"] < 3.0),
        STACKS=stacks,
        transfer_conditions=transfer_conds,
        locked=b,
        key_alignment=align,
        margin_q0=mq0, margin_para=mp,
        margin_real_weights=[margin_vs_ctrls("transferred_real_weights", True), margin_vs_ctrls("transferred_real_weights", False)],
        arms=arms_out,
        leak_single=lk1, leak_t3_baseline=lk_t3,
        same_edit_spec_transferred=same_edit_spec("transferred"),
        same_edit_spec_t3_baseline=same_edit_spec("t3_baseline"),
        leak_stack20_heldout=lk20, leak_stack20_instack=lki20,
        collateral={a: col_stats(a) for a in sorted({x["arm"] for x in col_rows})},
        follows_other_value_swap=follows_swap,
        follows_other_value_swap_q0=follows_swap_q0,
        real_weight_single_mismatches_of_560=ma["single_mismatches_560"],
        real_weight_stack20_mismatches=mb["stack20_mismatches"],
        per_relation_q0=per_rel,
        unedited_real_acc=round(100.0 * float(rb["acc"]), 2),
        phi_weights_unchanged=True,
    )
    json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1)
    print(json.dumps(verdict, indent=1))

if __name__ == "__main__":
    dict(qs1=run_qs1, ps1_a=run_ps1_a, ps1_b=run_ps1_b, merge=run_merge)[sys.argv[1]]()
