"""Stage 1 dev lock script (NEVER opens s1!):
Fits & hashes pure fact-free bg_delta residual maps (r=2.0, 10.0) on 96 train bg names,
sweeps V=rotation (prose_only & prose_plus_bg) with center=True, beta=0.0, lam=0.01
on 1L (q11->p8) and M4 (q8..11->p5..8) + exact Thread 3 reference on dev,
and writes locked.json + updated maps_sha256.json BEFORE s1 is ever opened."""
import gc, json
import numpy as np
import mlx.core as mx
from common import *
from engine import *
import memit
from stage0 import ask, single_leak_pairs, make_groups, leak_pairs_for_groups, dis_golds
from stage1 import DATA, MAPS, OUT, S0_STATS, q_win, load_phi_stats, load_map, apply_map, map_key_phi, cos_mean

def fit_and_save_bg_delta(ql, pl, ridge_mult):
    bi = np.load(DATA / "pairs_bg_ent.npy")
    bg_perm = np.random.default_rng(42).permutation(np.unique(bi))
    te = np.isin(bi, bg_perm[:24])
    xb = np.load(DATA / f"q_bg_mid_{ql}.npy").astype(np.float64)
    yb = np.load(DATA / f"p_bg_mid_{pl}.npy").astype(np.float64)
    xtr, ytr, xte, yte = xb[~te], yb[~te], xb[te], yb[te]
    mx_, my = xtr.mean(0), ytr.mean(0)
    xc, yc = xtr - mx_, ytr - my
    G = xc.T @ xc
    tr = float(np.trace(G)) / len(G)
    G[np.diag_indices(len(G))] += ridge_mult * tr
    W = np.linalg.solve(G, xc.T @ yc)
    pred = xc @ W
    W *= float(np.sqrt((yc ** 2).sum() / max((pred ** 2).sum(), 1e-12)))
    M = dict(W=W.astype(np.float32), mx=mx_.astype(np.float32), my=my.astype(np.float32))
    fn = f"map_mid_q{ql}_p{pl}_bg_delta_r{int(ridge_mult)}.npz"
    np.savez(MAPS / fn, **M)
    h = fsha(MAPS / fn)
    pred_te = (xte - mx_) @ W
    c_te = cos_mean(pred_te, yte - my)
    return fn, h, M, round(c_te, 4)

def main():
    dev, B, F, don = load_data("dev")
    grps = make_groups(dev, sz=20, seed=5)
    W_q = np.load(DATA / "q_dev.npz")
    rels = [e["relation"] for e in dev]
    n_E = len(dev)
    fd = [f for f in F if f["split"] == "dev"]
    b0_real = np.array(json.load(open(S0_STATS / "real_dev_base.json"))["hit"], int)

    # 1. Fit & hash bg_delta residual maps on CPU (zero GPU)
    maps_h = json.load(open(OUT / "maps_sha256.json"))
    map_q = json.load(open(OUT / "map_quality.json"))
    delta_maps = {}
    for rm in (2.0, 10.0):
        for ql, pl in zip(q_win(11, 4), [5, 6, 7, 8]):
            fn, h, M, c_te = fit_and_save_bg_delta(ql, pl, rm)
            maps_h[fn] = h
            map_q[fn] = dict(bg_delta_heldout_cos=c_te, ridge_mult=rm)
            delta_maps[(ql, pl, rm)] = (fn, M)
            say(f"saved {fn} bg_cos_c={c_te}")
    json.dump(maps_h, open(OUT / "maps_sha256.json", "w"), indent=1)
    json.dump(map_q, open(OUT / "map_quality.json", "w"), indent=1)

    # 2. Evaluate cleanly on dev (single + leak + col + stack20)
    with gpu(max_minutes=14.0):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J = ask(lm, dev)
        it_by_e = [[lm.ids(p, dev[i]["name"]) for (_, _, p) in J[4 * i:4 * i + 4]] for i in range(n_E)]
        it_all = [x for row in it_by_e for x in row]
        ix1 = np.repeat(np.arange(n_E), 4)[:, None]
        itr_real = [lm.ids(realq(f), f["subject"]) for f in fd]
        q0_all = [it_by_e[j][0] for j in range(n_E)]
        tx_base = lm.answer(q0_all, batch=64)[0]
        lp1 = single_leak_pairs(dev, k_per=3, seed=11)
        lk_s_base = {(i, j): int(hit(tx_base[j], golds(dev[i]))) for i, j in lp1}
        it_l1 = [it_by_e[j][0] for _, j in lp1]
        ix_l1 = np.array([i for i, _ in lp1])[:, None]
        lp_grp = leak_pairs_for_groups(dev, grps, k_per=3, seed=11)
        rg = np.random.default_rng(3)
        pick_r = np.stack([rg.permutation(len(fd))[:20] for _ in dev])

        w_dev = [lm.ids(fill(c, e["name"]), e["name"]) for e in dev for c in WRITE_CTX]
        cap_own = lm.capture(w_dev, [5, 6, 7, 8], batch=64)
        k_own = {pl: cap_own[(pl, "a")].reshape(n_E, len(WRITE_CTX), -1).mean(1).astype(np.float64) for pl in [5, 6, 7, 8]}
        del cap_own; clear()

        def apply_mid(M, ql, pl):
            x = W_q[f"mid{ql}"]
            N, mc, _ = x.shape
            z_np = apply_map(M, x.reshape(-1, x.shape[-1])).reshape(N, mc, -1)
            ly = lm.layers[pl]
            dt = ly.post_attention_layernorm.weight.dtype
            a = lm.inner(ly.mlp, ly.post_attention_layernorm(mx.array(z_np.astype(np.float32)).astype(dt))).astype(mx.float32).mean(1)
            mx.eval(a)
            return np.array(a, dtype=np.float64)

        # Compute Cholesky 1 layer at a time inside prep_src to keep footprint << 14 GB (never cache 4 float64 matrices!)
        def prep_src(key_map_type, v_corp, v_kind, p_win, q_w, center):
            K1, Vs, wcs = {}, {}, []
            for ql, pl in zip(q_w, p_win):
                if key_map_type.startswith("bg_delta_r"):
                    rm = float(key_map_type.split("_r")[1])
                    kp = apply_mid(delta_maps[(ql, pl, rm)][1], ql, pl)
                else:
                    kp = map_key_phi(lm, W_q, ql, pl, key_map_type, "rotation", "mid").astype(np.float64)
                clear()
                C_neu, _, mu_bg = load_phi_stats(pl)
                C0 = memit.build_preconditioner(C_neu, None, beta=0.0, lam=0.01, inplace=True)
                L_ch = memit.cholesky_factor(C0)
                del C0, C_neu; gc.collect()
                ku = memit.center_keys(kp, rels, mu_bg if center else None)
                ko_u = memit.center_keys(k_own[pl], rels, mu_bg if center else None)
                zo = memit.solve_with_chol(L_ch, ko_u)
                ko_w = (zo / (zo * ko_u).sum(1, keepdims=True)).astype(np.float32)
                z = memit.solve_with_chol(L_ch, ku)
                kw = (z / ((z * ku).sum(1, keepdims=True) * 1.1)).astype(np.float32)
                del L_ch; gc.collect()
                K1[pl] = kw
                Vs[pl] = apply_map(load_map("out", ql, pl, v_corp, v_kind), W_q[f"v{ql}"], linear=True).astype(np.float32)
                wcs.append(cos_mean(kw, ko_w))
            return K1, Vs, float(np.mean(wcs))

        specs = [
            # (tag, key_map_type, v_corp, v_kind, p_win, q_w, center, alphas)
            ("1L_bgd2_v_prrot",  "bg_delta_r2",  "prose_only",    "rotation", [8], [11], True, [2.0, 3.0, 4.0, 5.0]),
            ("1L_bgd10_v_prrot", "bg_delta_r10", "prose_only",    "rotation", [8], [11], True, [2.0, 3.0, 4.0, 5.0]),
            ("1L_bgd2_v_bgrot",  "bg_delta_r2",  "prose_plus_bg", "rotation", [8], [11], True, [2.0, 3.0, 4.0, 5.0]),
            ("1L_bgd10_v_bgrot", "bg_delta_r10", "prose_plus_bg", "rotation", [8], [11], True, [2.0, 3.0, 4.0, 5.0]),
            ("M4_bgd2_v_prrot",  "bg_delta_r2",  "prose_only",    "rotation", [5, 6, 7, 8], q_win(11, 4), True, [8.0, 12.0, 16.0]),
            ("M4_bgd10_v_bgrot", "bg_delta_r10", "prose_plus_bg", "rotation", [5, 6, 7, 8], q_win(11, 4), True, [8.0, 12.0, 16.0]),
            ("T3_prose_rot",     "prose_only",   "prose_only",    "rotation", [8], [11], False, [4.0, 6.0]),
        ]
        all_rows = []
        for tag, kmt, vc, vk, pw, qw, ctr, alphas in specs:
            M = len(pw)
            K1, Vs, wcos = prep_src(kmt, vc, vk, pw, qw, ctr)
            for a in alphas:
                ed1 = {pl: (((a / M) * Vs[pl]).astype(np.float32), K1[pl], ix1) for pl in pw}
                tx1, gn1, _ = lm.answer(it_all, edits=ed1, batch=64)
                h1 = np.array([hit(t, golds(dev[i])) for (i, _, _), t in zip(J, tx1)], int).reshape(n_E, 4)
                q0, pa = 100.0 * float(h1[:, 0].mean()), 100.0 * float(h1[:, 1:].mean())
                gq = float(gn1.reshape(n_E, 4)[:, 0].mean())
                tx_l, gn_l, _ = lm.answer(it_l1, edits={pl: (((a / M) * Vs[pl]).astype(np.float32), K1[pl], ix_l1) for pl in pw}, batch=64)
                lk = 100.0 * float(np.mean([hit(t, golds(dev[i])) for t, (i, _) in zip(tx_l, lp1)]))
                lkr = 100.0 * float(np.mean([int(hit(t, golds(dev[i]))) - lk_s_base[(i, j)] for t, (i, j) in zip(tx_l, lp1)]))
                gl = float(gn_l.mean())
                # Single-edit collateral on 20 random real_dev facts per entity (fast exact match to Thread 3!)
                it_c = [itr_real[j] for i in range(n_E) for j in pick_r[i]]
                ix_c = np.repeat(np.arange(n_E), 20)[:, None]
                tx_c = lm.answer(it_c, edits={pl: (((a / M) * Vs[pl]).astype(np.float32), K1[pl], ix_c) for pl in pw}, batch=64)[0]
                col1 = 100.0 * float(np.mean([int(b0_real[j]) - int(hit(t, golds(fd[j]), True)) for t, j in zip(tx_c, pick_r.ravel())]))
                row = dict(tag=tag, key_map=kmt, v_corpus=vc, v_kind=vk, M=M, p_win=pw, q_win=qw, q_end=qw[-1],
                           center=ctr, beta=0.0, lam=0.01, rho=0.1, alpha=a, wcos=round(wcos, 4),
                           s1_q0=round(q0, 2), s1_para=round(pa, 2), s1_leak=round(lk, 2), s1_leak_rise=round(lkr, 2),
                           s1_col=round(col1, 2), g_q0=round(gq, 3), g_lk=round(gl, 3), g_ratio=round(gq / max(gl, 1e-6), 2))
                all_rows.append(row)
                say(f"  {tag:18s} a={a:4.1f} wcos={wcos:.3f} | q0={q0:5.1f} para={pa:5.1f} lk={lk:4.1f}(+{lkr:4.1f}) col={col1:+4.2f} r={row['g_ratio']:.2f}x")
        clear()
        assert lm.weight_hash() == w0

    # Pre-registered dev selection rule:
    # Best min(q0/35, para/25) with s1_leak_rise <= 10.0 and s1_col <= 3.0 (preferring bg_delta on tie!)
    cand_p1 = [r for r in all_rows if r["s1_leak_rise"] <= 10.0 and r["s1_col"] <= 3.0]
    if not cand_p1:
        cand_p1 = [r for r in all_rows if r["s1_col"] <= 3.0]
    best = max(cand_p1, key=lambda r: (min(r["s1_q0"] / 35.0, r["s1_para"] / 25.0), r["s1_q0"], -r["s1_leak_rise"]))
    json.dump(all_rows, open(OUT / "lock_sweep.json", "w"), indent=1)
    json.dump(dict(locked=best, maps_sha256=maps_h, n_eval=len(all_rows)), open(OUT / "locked.json", "w"), indent=1)
    say("LOCKED STAGE 1:", json.dumps(best, indent=1))

if __name__ == "__main__":
    main()
