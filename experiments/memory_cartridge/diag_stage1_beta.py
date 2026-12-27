"""Laser-fast Stage 1 dev diagnostic #2 (NEVER opens s1!):
Tests the exact money hypotheses revealed by diag_stage1_dev:
1. Can prose_plus_bg (wcos=0.40, 3.7x Thread 3!) survive beta in {0.5, 2, 5, 10, 25} & center={False,True} to crush leak & enable stack20?
2. Does cross-depth Qwen (key=q20, val=q11 -> p8) beat pure q11?
3. Does M4 [5..8] at properly scaled alpha in {8, 16, 24} beat 1L on stack20?
Measures single q0/para/leak/gain_ratio AND dev stack20 q0/para/lk_h/lk_i/col!"""
import gc, json
import numpy as np
from common import *
from engine import *
import memit
from stage0 import ask, single_leak_pairs, make_groups, leak_pairs_for_groups, dis_golds
from stage1 import DATA, OUT, S0_STATS, q_win, load_phi_stats, load_map, apply_map, map_key_phi, cos_mean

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

        # Sources (name, key_q_win, val_q_win, p_win, corpus, kind, alphas)
        srcs = [
            ("1L_q11_prose_rot",   [11], [11], [8], "prose_only",    "rotation",     [4.0, 8.0]),
            ("1L_q11_bg_rot",      [11], [11], [8], "prose_plus_bg", "rotation",     [4.0, 8.0]),
            ("1L_q11_bg_ridge",    [11], [11], [8], "prose_plus_bg", "ridge_scaled", [4.0, 8.0]),
            ("1L_kq20_vq11_ridge", [20], [11], [8], "prose_plus_bg", "ridge_scaled", [4.0, 8.0]),
            ("M4_q11_bg_ridge",    q_win(11, 4), q_win(11, 4), [5, 6, 7, 8], "prose_plus_bg", "ridge_scaled", [8.0, 16.0, 24.0]),
            ("M4_q11_bg_rot",      q_win(11, 4), q_win(11, 4), [5, 6, 7, 8], "prose_plus_bg", "rotation",     [8.0, 16.0, 24.0]),
        ]
        raw_K, raw_V = {}, {}
        for name, kw, vw, pw, corp, kind, _ in srcs:
            raw_K[name], raw_V[name] = {}, {}
            for kql, vql, pl in zip(kw, vw, pw):
                raw_K[name][pl] = map_key_phi(lm, W_q, kql, pl, corp, kind, "mid").astype(np.float64)
                raw_V[name][pl] = apply_map(load_map("out", vql, pl, corp, kind), W_q[f"v{vql}"], linear=True).astype(np.float32)

        preconds = [
            (0.0,  0.01, False),
            (0.5,  0.01, False),
            (2.0,  0.01, False),
            (5.0,  0.01, False),
            (10.0, 0.01, False),
            (25.0, 0.01, False),
            (2.0,  0.01, True),
            (10.0, 0.01, True),
            (2.0,  0.1,  False),
            (10.0, 0.1,  False),
        ]
        rows = []
        for beta, lam, center in preconds:
            Z_by, Kc_by, K1_by = {s[0]: {} for s in srcs}, {s[0]: {} for s in srcs}, {s[0]: {} for s in srcs}
            wcos_by, gown_by = {s[0]: [] for s in srcs}, {s[0]: [] for s in srcs}
            for pl in [5, 6, 7, 8]:
                need = [s for s in srcs if pl in s[3]]
                if not need:
                    continue
                clear()
                C_neu, C_bg, mu_bg = load_phi_stats(pl)
                C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
                del C_bg
                L_chol = memit.cholesky_factor(C0)
                del C0, C_neu; gc.collect()
                ko_u = memit.center_keys(k_own[pl], rels, mu_bg if center else None)
                zo = memit.solve_with_chol(L_chol, ko_u)
                ko_w = (zo / (zo * ko_u).sum(1, keepdims=True)).astype(np.float32)
                for name, _, _, pw, _, _, _ in need:
                    ku = memit.center_keys(raw_K[name][pl], rels, mu_bg if center else None)
                    z = memit.solve_with_chol(L_chol, ku)
                    kw = (z / (z * ku).sum(1, keepdims=True)).astype(np.float32)
                    Z_by[name][pl] = z.astype(np.float32)
                    Kc_by[name][pl] = ku.astype(np.float32)
                    K1_by[name][pl] = kw
                    wcos_by[name].append(cos_mean(kw, ko_w))
                    gown_by[name].append(float((kw.astype(np.float64) * k_own[pl]).sum(1).mean()))
                del L_chol; gc.collect()

            say(f"\n=== beta={beta} lam={lam} center={center} ===")
            for name, _, _, pw, _, _, alphas in srcs:
                M = len(pw)
                wcos, go = float(np.mean(wcos_by[name])), float(np.mean(gown_by[name]))
                for a in alphas:
                    # Single
                    ed1 = {pl: (((a / M) * raw_V[name][pl]).astype(np.float32), K1_by[name][pl], ix1) for pl in pw}
                    tx1, gn1, _ = lm.answer(it_all, edits=ed1, batch=64)
                    h1 = np.array([hit(t, golds(dev[i])) for (i, _, _), t in zip(J, tx1)], int).reshape(n_E, 4)
                    q0, pa = 100.0 * float(h1[:, 0].mean()), 100.0 * float(h1[:, 1:].mean())
                    g_q0 = float(gn1.reshape(n_E, 4)[:, 0].mean())
                    rec = dict(name=name, beta=beta, lam=lam, center=center, alpha=a,
                               wcos=round(wcos, 3), g_own=round(go, 3), g_q0=round(g_q0, 3),
                               s1_q0=round(q0, 1), s1_para=round(pa, 1))
                    if q0 >= 25.0:
                        tx_l, gn_l, _ = lm.answer(it_l1, edits={pl: (((a / M) * raw_V[name][pl]).astype(np.float32), K1_by[name][pl], ix_l1) for pl in pw}, batch=64)
                        lk = 100.0 * float(np.mean([hit(t, golds(dev[i])) for t, (i, _) in zip(tx_l, lp1)]))
                        lkr = 100.0 * float(np.mean([int(hit(t, golds(dev[i]))) - lk_s_base[(i, j)] for t, (i, j) in zip(tx_l, lp1)]))
                        rec.update(s1_lk=round(lk, 1), s1_lkr=round(lkr, 1), g_lk=round(float(gn_l.mean()), 3))
                        # Also run dev stack20!
                        q20, p20, lkh20, lki20, col20 = [], [], [], [], []
                        for gi, g in enumerate(grps):
                            N = len(g)
                            edg = {}
                            for pl in pw:
                                Ke, _ = memit.solve_dual_from_Z(Z_by[name][pl][g], Kc_by[name][pl][g], rho=0.1)
                                edg[pl] = (((a / M) * raw_V[name][pl][g]).astype(np.float32), Ke)
                            it_g = [it_by_e[i][q] for i in g for q in range(4)]
                            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
                            tx_g = lm.answer(it_g, edits={pl: (D, K, ix_g) for pl, (D, K) in edg.items()}, batch=64)[0]
                            for pos, i in enumerate(g):
                                qt = tx_g[4 * pos]
                                q20.append(int(hit(qt, golds(dev[i]))))
                                for q in range(1, 4):
                                    p20.append(int(hit(tx_g[4 * pos + q], golds(dev[i]))))
                                others = [j for j in g if j != i and dev[j]["relation"] == dev[i]["relation"] and dis_golds(dev[i], dev[j])]
                                lki20.append(int(any(hit(qt, golds(dev[j])) for j in others)))
                            lps = [x for x in lp_grp if x[0] == gi]
                            it_lg = [it_by_e[j][0] for _, _, j in lps]
                            ix_lg = np.repeat(np.arange(N)[None, :], len(it_lg), 0)
                            tx_lg = lm.answer(it_lg, edits={pl: (D, K, ix_lg) for pl, (D, K) in edg.items()}, batch=64)[0]
                            for t, (_, i, j) in zip(tx_lg, lps):
                                lkh20.append(int(hit(t, golds(dev[i]))))
                            ix_r = np.repeat(np.arange(N)[None, :], len(itr_real), 0)
                            tx_r = lm.answer(itr_real, edits={pl: (D, K, ix_r) for pl, (D, K) in edg.items()}, batch=64)[0]
                            hr = np.array([hit(t, golds(f), True) for t, f in zip(tx_r, fd)], int)
                            col20.append(100.0 * float((b0_real - hr).mean()))
                        rec.update(st20_q0=round(100.0 * float(np.mean(q20)), 1),
                                   st20_para=round(100.0 * float(np.mean(p20)), 1),
                                   st20_lkh=round(100.0 * float(np.mean(lkh20)), 1),
                                   st20_lki=round(100.0 * float(np.mean(lki20)), 1),
                                   st20_col=round(float(np.mean(col20)), 1))
                        say(f"  {name:18s} a={a:4.1f} wcos={wcos:.3f} | s1={rec['s1_q0']:4.1f}/{rec['s1_para']:4.1f} lk={rec['s1_lk']:4.1f}({rec['g_q0']:.2f}/{rec['g_lk']:.2f}) | st20={rec['st20_q0']:4.1f}/{rec['st20_para']:4.1f} lkh={rec['st20_lkh']:4.1f} lki={rec['st20_lki']:4.1f} col={rec['st20_col']:+4.1f}")
                    else:
                        say(f"  {name:18s} a={a:4.1f} wcos={wcos:.3f} | s1={rec['s1_q0']:4.1f}/{rec['s1_para']:4.1f} g_q0={g_q0:.3f}")
                    rows.append(rec)
        assert lm.weight_hash() == w0
    json.dump(rows, open(OUT / "diag_stage1_beta.json", "w"), indent=1)
    say("DIAG BETA DONE")

if __name__ == "__main__":
    main()
