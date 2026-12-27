"""Ultra-fast (~4m) dev-only Stage 1 test of center=True with beta in {0.0, 0.05, 0.2} + bg_delta residual map!
NEVER opens s1! Tests whether cancelling mu_bg WITHOUT heavy C_bg noise amplification boosts g_q0/g_lk past 1.9x and cracks stack20!"""
import gc, json
import numpy as np
import mlx.core as mx
from common import *
from engine import *
import memit
from stage0 import ask, single_leak_pairs, make_groups, leak_pairs_for_groups, dis_golds
from stage1 import DATA, OUT, S0_STATS, q_win, load_phi_stats, load_map, apply_map, map_key_phi, cos_mean

def fit_bg_delta_map(ql, pl, ridge_mult=2.0):
    """Pure fact-free, donor-free residual map (mid_q - mu_bg_q) -> (mid_p - mu_bg_p) on 96 train bg names."""
    bi = np.load(DATA / "pairs_bg_ent.npy")
    bg_perm = np.random.default_rng(42).permutation(np.unique(bi))
    te = np.isin(bi, bg_perm[:24])
    xb = np.load(DATA / f"q_bg_mid_{ql}.npy").astype(np.float64)
    yb = np.load(DATA / f"p_bg_mid_{pl}.npy").astype(np.float64)
    xtr, ytr = xb[~te], yb[~te]
    mx_, my = xtr.mean(0), ytr.mean(0)
    xc, yc = xtr - mx_, ytr - my
    G = xc.T @ xc
    tr = float(np.trace(G)) / len(G)
    G[np.diag_indices(len(G))] += ridge_mult * tr
    W = np.linalg.solve(G, xc.T @ yc)
    # Match std of target residual
    pred = xc @ W
    W *= float(np.sqrt((yc ** 2).sum() / max((pred ** 2).sum(), 1e-12)))
    return dict(W=W.astype(np.float32), mx=mx_.astype(np.float32), my=my.astype(np.float32))

def main():
    dev, B, F, don = load_data("dev")
    grps = make_groups(dev, sz=20, seed=5)
    W_q = np.load(DATA / "q_dev.npz")
    rels = [e["relation"] for e in dev]
    n_E = len(dev)
    fd = [f for f in F if f["split"] == "dev"]
    b0_real = np.array(json.load(open(S0_STATS / "real_dev_base.json"))["hit"], int)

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

        w_dev = [lm.ids(fill(c, e["name"]), e["name"]) for e in dev for c in WRITE_CTX]
        cap_own = lm.capture(w_dev, [5, 6, 7, 8], batch=64)
        k_own = {pl: cap_own[(pl, "a")].reshape(n_E, len(WRITE_CTX), -1).mean(1).astype(np.float64) for pl in [5, 6, 7, 8]}
        del cap_own; clear()

        def apply_mid_map(M, ql, pl):
            x = W_q[f"mid{ql}"]
            N, mc, _ = x.shape
            z_np = apply_map(M, x.reshape(-1, x.shape[-1])).reshape(N, mc, -1)
            ly = lm.layers[pl]
            dt = ly.post_attention_layernorm.weight.dtype
            a = lm.inner(ly.mlp, ly.post_attention_layernorm(mx.array(z_np.astype(np.float32)).astype(dt))).astype(mx.float32).mean(1)
            mx.eval(a)
            return np.array(a, dtype=np.float64)

        srcs = {
            "1L_q11_prose_rot":   ([8], {8: map_key_phi(lm, W_q, 11, 8, "prose_only", "rotation", "mid").astype(np.float64)},
                                        {8: apply_map(load_map("out", 11, 8, "prose_only", "rotation"), W_q["v11"], linear=True).astype(np.float32)}, [4.0, 8.0]),
            "1L_q11_bg_ridge":    ([8], {8: map_key_phi(lm, W_q, 11, 8, "prose_plus_bg", "ridge_scaled", "mid").astype(np.float64)},
                                        {8: apply_map(load_map("out", 11, 8, "prose_plus_bg", "ridge_scaled"), W_q["v11"], linear=True).astype(np.float32)}, [4.0, 8.0]),
            "1L_q11_bg_delta":    ([8], {8: apply_mid_map(fit_bg_delta_map(11, 8, 2.0), 11, 8)},
                                        {8: apply_map(load_map("out", 11, 8, "prose_plus_bg", "ridge_scaled"), W_q["v11"], linear=True).astype(np.float32)}, [4.0, 8.0]),
            "1L_q11_bg_delta_vr": ([8], {8: apply_mid_map(fit_bg_delta_map(11, 8, 2.0), 11, 8)},
                                        {8: apply_map(load_map("out", 11, 8, "prose_only", "rotation"), W_q["v11"], linear=True).astype(np.float32)}, [4.0, 8.0]),
            "M4_q11_bg_delta":    ([5, 6, 7, 8],
                                   {pl: apply_mid_map(fit_bg_delta_map(ql, pl, 2.0), ql, pl) for ql, pl in zip(q_win(11, 4), [5, 6, 7, 8])},
                                   {pl: apply_map(load_map("out", ql, pl, "prose_plus_bg", "ridge_scaled"), W_q[f"v{ql}"], linear=True).astype(np.float32) for ql, pl in zip(q_win(11, 4), [5, 6, 7, 8])},
                                   [8.0, 16.0]),
        }

        preconds = [
            (0.0,  0.01, True,  0.1),
            (0.0,  0.1,  True,  0.1),
            (0.05, 0.01, True,  0.1),
            (0.0,  0.01, True,  1.0),
            (0.0,  0.1,  False, 1.0),   # compare rho=1.0 damping on uncentered too!
        ]
        rows = []
        for beta, lam, center, rho in preconds:
            Z_by, Kc_by, K1_by, wcos_by = {k: {} for k in srcs}, {k: {} for k in srcs}, {k: {} for k in srcs}, {k: [] for k in srcs}
            for pl in [5, 6, 7, 8]:
                need = [k for k, v in srcs.items() if pl in v[0]]
                if not need: continue
                clear()
                C_neu, C_bg, mu_bg = load_phi_stats(pl)
                C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
                del C_bg
                L_chol = memit.cholesky_factor(C0)
                del C0, C_neu; gc.collect()
                ko_u = memit.center_keys(k_own[pl], rels, mu_bg if center else None)
                zo = memit.solve_with_chol(L_chol, ko_u)
                ko_w = (zo / (zo * ko_u).sum(1, keepdims=True)).astype(np.float32)
                for name in need:
                    ku = memit.center_keys(srcs[name][1][pl], rels, mu_bg if center else None)
                    z = memit.solve_with_chol(L_chol, ku)
                    kw = (z / ((z * ku).sum(1, keepdims=True) * (1.0 + rho))).astype(np.float32)
                    Z_by[name][pl], Kc_by[name][pl], K1_by[name][pl] = z.astype(np.float32), ku.astype(np.float32), kw
                    wcos_by[name].append(cos_mean(kw, ko_w))
                del L_chol; gc.collect()

            say(f"\n=== beta={beta} lam={lam} center={center} rho={rho} ===")
            for name, (pw, _, rv, alphas) in srcs.items():
                M = len(pw)
                wcos = float(np.mean(wcos_by[name]))
                for a in alphas:
                    ed1 = {pl: (((a / M) * rv[pl]).astype(np.float32), K1_by[name][pl], ix1) for pl in pw}
                    tx1, gn1, _ = lm.answer(it_all, edits=ed1, batch=64)
                    h1 = np.array([hit(t, golds(dev[i])) for (i, _, _), t in zip(J, tx1)], int).reshape(n_E, 4)
                    q0, pa = 100.0 * float(h1[:, 0].mean()), 100.0 * float(h1[:, 1:].mean())
                    g_q0 = float(gn1.reshape(n_E, 4)[:, 0].mean())
                    tx_l, gn_l, _ = lm.answer(it_l1, edits={pl: (((a / M) * rv[pl]).astype(np.float32), K1_by[name][pl], ix_l1) for pl in pw}, batch=64)
                    lk = 100.0 * float(np.mean([hit(t, golds(dev[i])) for t, (i, _) in zip(tx_l, lp1)]))
                    g_lk = float(gn_l.mean())
                    ratio = g_q0 / max(g_lk, 1e-6)
                    rec = dict(name=name, beta=beta, lam=lam, center=center, rho=rho, alpha=a,
                               wcos=round(wcos, 3), s1_q0=round(q0, 1), s1_para=round(pa, 1),
                               s1_lk=round(lk, 1), g_q0=round(g_q0, 3), g_lk=round(g_lk, 3), g_ratio=round(ratio, 2))
                    if q0 >= 25.0:
                        q20, p20, lkh20, lki20, col20 = [], [], [], [], []
                        for gi, g in enumerate(grps):
                            N = len(g)
                            edg = {pl: (((a / M) * rv[pl][g]).astype(np.float32), memit.solve_dual_from_Z(Z_by[name][pl][g], Kc_by[name][pl][g], rho=rho)[0]) for pl in pw}
                            it_g = [it_by_e[i][q] for i in g for q in range(4)]
                            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
                            tx_g = lm.answer(it_g, edits={pl: (D, K, ix_g) for pl, (D, K) in edg.items()}, batch=64)[0]
                            for pos, i in enumerate(g):
                                qt = tx_g[4 * pos]
                                q20.append(int(hit(qt, golds(dev[i]))))
                                for q in range(1, 4): p20.append(int(hit(tx_g[4 * pos + q], golds(dev[i]))))
                                others = [j for j in g if j != i and dev[j]["relation"] == dev[i]["relation"] and dis_golds(dev[i], dev[j])]
                                lki20.append(int(any(hit(qt, golds(dev[j])) for j in others)))
                            lps = [x for x in lp_grp if x[0] == gi]
                            tx_lg = lm.answer([it_by_e[j][0] for _, _, j in lps], edits={pl: (D, K, np.repeat(np.arange(N)[None, :], len(lps), 0)) for pl, (D, K) in edg.items()}, batch=64)[0]
                            for t, (_, i, _) in zip(tx_lg, lps): lkh20.append(int(hit(t, golds(dev[i]))))
                            tx_r = lm.answer(itr_real, edits={pl: (D, K, np.repeat(np.arange(N)[None, :], len(itr_real), 0)) for pl, (D, K) in edg.items()}, batch=64)[0]
                            col20.append(100.0 * float((b0_real - np.array([hit(t, golds(f), True) for t, f in zip(tx_r, fd)], int)).mean()))
                        rec.update(st20_q0=round(100.0 * float(np.mean(q20)), 1), st20_para=round(100.0 * float(np.mean(p20)), 1),
                                   st20_lkh=round(100.0 * float(np.mean(lkh20)), 1), st20_lki=round(100.0 * float(np.mean(lki20)), 1),
                                   st20_col=round(float(np.mean(col20)), 1))
                        say(f"  {name:18s} a={a:4.1f} wcos={wcos:.3f} | s1={q0:4.1f}/{pa:4.1f} lk={lk:4.1f} r={ratio:.2f}x | st20={rec['st20_q0']:4.1f}/{rec['st20_para']:4.1f} lkh={rec['st20_lkh']:4.1f} lki={rec['st20_lki']:4.1f} col={rec['st20_col']:+4.1f}")
                    else:
                        say(f"  {name:18s} a={a:4.1f} wcos={wcos:.3f} | s1={q0:4.1f}/{pa:4.1f} lk={lk:4.1f} r={ratio:.2f}x ({g_q0:.2f}/{g_lk:.2f})")
                    rows.append(rec)
        assert lm.weight_hash() == w0
    json.dump(rows, open(OUT / "diag_stage1_center.json", "w"), indent=1)
    say("DIAG CENTER DONE")

if __name__ == "__main__":
    main()
