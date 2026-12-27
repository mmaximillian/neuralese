"""Fast dev-only diagnostic for Stage 1 (NEVER opens s1!):
Why did beta=50, lam=0.01, center=True starve key gain in pdev?
Sweeps beta in {0, 1, 5, 50}, lam in {0.001, 0.01, 0.1, 0.5}, center in {False, True}, alpha in {2, 4, 8}
plus exact Thread 3 single-layer (q11->p8, beta=0, lam=0.001, center=False) reference on our dev split!"""
import gc, json, sys
import numpy as np
from common import *
from engine import *
import memit
from stage0 import ask, single_leak_pairs, make_groups, leak_pairs_for_groups, dis_golds
from stage1 import (
    DATA, OUT, P_WINS, S0_STATS, q_win, load_phi_stats, load_map, apply_map,
    map_key_phi, cos_mean,
)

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
        lk_base = {(i, j): int(hit(tx_base[j], golds(dev[i]))) for i, j in lp1}
        it_l1 = [it_by_e[j][0] for _, j in lp1]
        ix_l1 = np.array([i for i, _ in lp1])[:, None]

        # Phi own keys at P=[5,6,7,8] for whitened cosine & gain_own diagnostics
        w_dev = [lm.ids(fill(c, e["name"]), e["name"]) for e in dev for c in WRITE_CTX]
        cap_own = lm.capture(w_dev, [5, 6, 7, 8], batch=64)
        k_own = {pl: cap_own[(pl, "a")].reshape(n_E, len(WRITE_CTX), -1).mean(1).astype(np.float64) for pl in [5, 6, 7, 8]}
        del cap_own
        clear()

        # Candidate transfer sources to compare head-to-head
        cands = [
            ("T3_1L_q11_p8_prose_rot", [11], [8], "prose_only", "rotation"),
            ("T3_1L_q11_p8_bg_rot",    [11], [8], "prose_plus_bg", "rotation"),
            ("T3_1L_q11_p8_bg_ridge",  [11], [8], "prose_plus_bg", "ridge_scaled"),
            ("T3_1L_q17_p8_bg_rot",    [17], [8], "prose_plus_bg", "rotation"),
            ("T3_1L_q17_p8_bg_ridge",  [17], [8], "prose_plus_bg", "ridge_scaled"),
            ("T3_1L_q20_p8_bg_ridge",  [20], [8], "prose_plus_bg", "ridge_scaled"),
            ("M4_q11_p58_bg_rot",      q_win(11, 4), [5, 6, 7, 8], "prose_plus_bg", "rotation"),
            ("M4_q11_p58_bg_ridge",    q_win(11, 4), [5, 6, 7, 8], "prose_plus_bg", "ridge_scaled"),
            ("M4_q17_p58_bg_rot",      q_win(17, 4), [5, 6, 7, 8], "prose_plus_bg", "rotation"),
            ("M4_q17_p58_bg_ridge",    q_win(17, 4), [5, 6, 7, 8], "prose_plus_bg", "ridge_scaled"),
            ("M4_q20_p58_bg_ridge",    q_win(20, 4), [5, 6, 7, 8], "prose_plus_bg", "ridge_scaled"),
        ]
        # Precompute raw mapped K & V
        raw_K, raw_V = {}, {}
        for name, qw, pw, corp, kind in cands:
            raw_K[name] = {}
            raw_V[name] = {}
            for ql, pl in zip(qw, pw):
                raw_K[name][pl] = map_key_phi(lm, W_q, ql, pl, corp, kind, "mid").astype(np.float64)
                raw_V[name][pl] = apply_map(load_map("out", ql, pl, corp, kind), W_q[f"v{ql}"], linear=True).astype(np.float32)

        # Preconditioner settings to test!
        preconds = [
            (0.0, 0.001, False),   # Thread 3 exact!
            (0.0, 0.01,  False),
            (0.0, 0.1,   False),
            (0.0, 0.5,   False),
            (0.5, 0.01,  False),
            (1.0, 0.01,  False),
            (2.0, 0.01,  False),
            (5.0, 0.01,  False),
            (2.0, 0.1,   True),
            (0.0, 0.1,   True),
        ]
        results = []
        for beta, lam, center in preconds:
            # Build Cholesky for [5,6,7,8]
            K1_by = {name: {} for name, *_ in cands}
            wcos_by = {name: [] for name, *_ in cands}
            g_own_by = {name: [] for name, *_ in cands}
            for pl in [5, 6, 7, 8]:
                need = [c for c in cands if pl in c[2]]
                if not need:
                    continue
                clear()
                C_neu, C_bg, mu_bg = load_phi_stats(pl)
                C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
                del C_bg
                L_chol = memit.cholesky_factor(C0)
                del C0, C_neu
                gc.collect()
                ko_use = memit.center_keys(k_own[pl], rels, mu_bg if center else None)
                zo = memit.solve_with_chol(L_chol, ko_use)
                ko_w = (zo / (zo * ko_use).sum(1, keepdims=True)).astype(np.float32)
                for name, qw, pw, corp, kind in need:
                    ku = memit.center_keys(raw_K[name][pl], rels, mu_bg if center else None)
                    z = memit.solve_with_chol(L_chol, ku)
                    kw = (z / (z * ku).sum(1, keepdims=True)).astype(np.float32)
                    K1_by[name][pl] = kw
                    wcos_by[name].append(cos_mean(kw, ko_w))
                    # Gain when queried with Phi's OWN raw key!
                    g_own_by[name].append(float((kw.astype(np.float64) * k_own[pl]).sum(1).mean()))
                del L_chol
                gc.collect()
            say(f"\n=== beta={beta} lam={lam} center={center} ===")
            for name, qw, pw, corp, kind in cands:
                M = len(pw)
                wcos = float(np.mean(wcos_by[name]))
                go = float(np.mean(g_own_by[name]))
                # Test alpha=4 (and 8 for multi-layer or gentle)
                alphas = [2.0, 4.0, 8.0] if (beta <= 2.0 and lam <= 0.1) else [4.0]
                best = None
                for a in alphas:
                    ed = {pl: (((a / M) * raw_V[name][pl]).astype(np.float32), K1_by[name][pl], ix1) for pl in pw}
                    tx, gn, _ = lm.answer(it_all, edits=ed, batch=64)
                    h = np.array([hit(t, golds(dev[i])) for (i, _, _), t in zip(J, tx)], int).reshape(n_E, 4)
                    q0, pa = 100.0 * float(h[:, 0].mean()), 100.0 * float(h[:, 1:].mean())
                    rec = dict(name=name, beta=beta, lam=lam, center=center, alpha=a,
                               q0=round(q0, 1), para=round(pa, 1), wcos=round(wcos, 4),
                               g_own=round(go, 3), g_q0=round(float(gn.mean()), 3))
                    if q0 >= 25.0:
                        tx_l = lm.answer(it_l1, edits={pl: (((a / M) * raw_V[name][pl]).astype(np.float32), K1_by[name][pl], ix_l1) for pl in pw}, batch=64)[0]
                        lk = 100.0 * float(np.mean([hit(t, golds(dev[i])) for t, (i, _) in zip(tx_l, lp1)]))
                        lkr = 100.0 * float(np.mean([int(hit(t, golds(dev[i]))) - lk_base[(i, j)] for t, (i, j) in zip(tx_l, lp1)]))
                        rec["leak"] = round(lk, 1)
                        rec["leak_rise"] = round(lkr, 1)
                    results.append(rec)
                    if best is None or q0 > best["q0"]:
                        best = rec
                lk_s = f"lk={best['leak']:.1f}(+{best['leak_rise']:.1f})" if "leak" in best else "lk=-"
                say(f"  {name:24s} wcos={wcos:.3f} g_own={go:.3f} | best a={best['alpha']:3.1f}: q0={best['q0']:5.1f} para={best['para']:5.1f} g_q0={best['g_q0']:.3f} {lk_s}")
        assert lm.weight_hash() == w0
    json.dump(results, open(OUT / "diag_stage1_dev.json", "w"), indent=1)
    say("DIAG DONE")

if __name__ == "__main__":
    main()
