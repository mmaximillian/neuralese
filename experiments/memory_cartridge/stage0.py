"""Stage 0 (Phi-4-mini ONLY): Multi-layer MEMIT + contrastive keys vs Thread 3 single-layer L8 baseline.
Phases (each runs under strict MLX caps + atomic GPU lock + <=14.5m chunk watchdog):
  prep       Neutral C_neu, synthetic bg C_bg & mu_bg, dev donor/base/real_dev caches (never opens s0/real_test)
  sweep      Resumable coarse + refined dev sweep over windows, mode, center, beta, lam, rho, alpha (saves sweep.jsonl)
  s0         Single pass on fresh s0 (7x20 groups) using locked.json; full controls, leak, collateral, real weights
  --smoke    dev-only 1-group (20 entities) smoke test + dense==factored check (Amendment 1 #1); never opens s0!
"""
import collections, gc, json, os, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from common import *
from engine import *
import memit

SM = "--smoke" in sys.argv
OUT = H / ("results_smoke0" if SM else "results_stage0")
STATS = OUT / "stats"
L_ALL = [5, 6, 7, 8, 9, 10, 11]
WINDOWS = [
    [5, 6, 7, 8],
    [6, 7, 8, 9],
    [7, 8, 9, 10],
    [8, 9, 10, 11],
    [5, 6, 7, 8, 9, 10],
    [6, 7, 8, 9, 10, 11],
]
# Fixed dev groups: 3 disjoint groups of 20 (60 entities out of 72 dev entities; remaining 12 available as extra held-out leak)
def make_groups(E, sz=20, seed=5):
    r = np.random.default_rng(seed)
    o = r.permutation(len(E))
    return [o[k:k + sz].tolist() for k in range(0, len(E) - sz + 1, sz)]

def neutral_texts():
    allE = [json.loads(l) for l in open(H / "entities.jsonl")]
    vals = list(dict.fromkeys(g for e in allE for g in golds(e)))
    c = json.load(open(R / "stranger/data/calibration_en.json"))["train_sentences"]
    x = [s for s in c if not hit(s.replace("\n", " "), vals)]
    return x[:400] if SM else x

def jsonl_write(path, rows):
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + ("\n" if rows else ""))

def jsonl_append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def ask(lm, E, qs=QS):
    return [(i, q, fill(T[e["relation"]][q], e["name"])) for i, e in enumerate(E) for q in qs]

def recall_matrix(E, J, tx):
    return np.array([hit(t, golds(E[i])) for (i, _, _), t in zip(J, tx)], int).reshape(len(E), -1)

def dis_golds(a, b):
    n1 = lambda s: " ".join(norm(s)).removeprefix("the ").removeprefix("a ").removeprefix("an ")
    return not ({n1(g) for g in golds(a)} & {n1(g) for g in golds(b)})

def leak_pairs_for_groups(E, grps, k_per=3, seed=11):
    """For each edit i in group g, up to k_per other-group entities j (same relation, disjoint golds)."""
    r = np.random.default_rng(seed)
    out = []
    for gi, g in enumerate(grps):
        gset = set(g)
        for i in g:
            cands = [j for j in range(len(E)) if j not in gset and E[j]["relation"] == E[i]["relation"] and dis_golds(E[i], E[j])]
            for j in r.permutation(cands)[:k_per]:
                out.append((gi, int(i), int(j)))
    return out

def single_leak_pairs(E, k_per=3, seed=11):
    r = np.random.default_rng(seed)
    out = []
    for i in range(len(E)):
        cands = [j for j in range(len(E)) if j != i and E[j]["relation"] == E[i]["relation"] and dis_golds(E[i], E[j])]
        for j in r.permutation(cands)[:k_per]:
            out.append((i, int(j)))
    return out

def load_layer_stats(l):
    C_neu = np.load(STATS / f"C_neu_{l}.npy").astype(np.float64)
    C_bg = np.load(STATS / f"C_bg_{l}.npy").astype(np.float64)
    mu_z = np.load(STATS / f"mu_bg_{l}.npz")
    mu_bg = {k: mu_z[k].astype(np.float64) for k in mu_z.files}
    return C_neu, C_bg, mu_bg

def get_precond_chol(l, beta, lam, cache_chol):
    key = (l, float(beta), float(lam))
    if key in cache_chol:
        return cache_chol[key]
    # Keep at most 1 float64 Cholesky factor in RAM (~0.54 GB) + clear Metal cache first to stay << 18 GB
    if len(cache_chol) >= 1:
        cache_chol.clear()
    clear()
    C_neu, C_bg, mu_bg = load_layer_stats(l)
    C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
    del C_bg
    L = memit.cholesky_factor(C0)
    del C0, C_neu
    gc.collect()
    cache_chol[key] = (L, mu_bg)
    return cache_chol[key]

def solve_group_memit(lm, E_sub, donor_mu_by_l, cfg, cache_chol, base_cap=None, mode_override=None):
    """Build multi-layer MEMIT edit dict {l: (R_l, K_eff_l, arange(N))} for one group E_sub (size N).
    Amendment 1 #1: mu_bg is used ONLY here at solve time (never subtracted at inference time!).
    Returns (edits_by_l, diag_dict)."""
    lays = cfg["layers"]
    M = len(lays)
    l_end = lays[-1]
    mode = mode_override or cfg["mode"]
    beta, lam, rho, alpha, center = cfg["beta"], cfg["lam"], cfg["rho"], cfg["alpha"], cfg["center"]
    N = len(E_sub)
    rels = [e["relation"] for e in E_sub]
    z_star = np.stack([donor_mu_by_l[l_end][(e["relation"], e["object"])] for e in E_sub]).astype(np.float64)
    w_items = [lm.ids(fill(c, e["name"]), e["name"]) for e in E_sub for c in WRITE_CTX]
    f_items = [lm.ids(fill("Fact: {X}", e["name"]), e["name"]) for e in E_sub]
    m_ctx = len(WRITE_CTX)
    idx_row = np.repeat(np.arange(N)[None, :], len(w_items), 0)
    idx_f = np.repeat(np.arange(N)[None, :], N, 0)

    edits = {}
    max_mu_proj = 0.0
    max_cond_G = 0.0
    max_k_norm = 0.0
    if mode == "static":
        if base_cap is None:
            cap_w = lm.capture(w_items, lays, batch=64)
            cap_f = lm.capture(f_items, [l_end], batch=64)
        else:
            cap_w, cap_f = base_cap
        h0 = cap_f[(l_end, "out")].astype(np.float64)
        R_share = ((alpha / M) * (z_star - h0)).astype(np.float32)
        for l in lays:
            K_raw = cap_w[(l, "a")].reshape(N, m_ctx, -1).mean(1).astype(np.float64)
            L_chol, mu_bg = get_precond_chol(l, beta, lam, cache_chol)
            K_use = memit.center_keys(K_raw, rels, mu_bg if center else None)
            Z = memit.solve_with_chol(L_chol, K_use)
            K_eff, G = memit.solve_dual_from_Z(Z, K_use, rho=rho)
            edits[l] = (R_share.copy(), K_eff, np.arange(N))
            # Audit logs: check mu_bg projection and conditioning
            mu_mat = np.stack([mu_bg[r] for r in rels]).astype(np.float64)
            max_mu_proj = max(max_mu_proj, float(np.abs((mu_mat * K_eff).sum(1)).max()))
            try:
                max_cond_G = max(max_cond_G, float(np.linalg.cond(G)))
            except Exception:
                pass
            max_k_norm = max(max_k_norm, float(np.linalg.norm(K_eff, axis=1).max()))
    elif mode == "iterative":
        for i, l in enumerate(lays):
            active_w = {ll: (D, K, idx_row) for ll, (D, K, _) in edits.items()} if edits else None
            active_f = {ll: (D, K, idx_f) for ll, (D, K, _) in edits.items()} if edits else None
            if i == 0 and base_cap is not None:
                cap_w, cap_f = base_cap
                K_raw = cap_w[(l, "a")].reshape(N, m_ctx, -1).mean(1).astype(np.float64)
                h_cur = cap_f[(l_end, "out")].astype(np.float64)
            else:
                cap_w = lm.capture(w_items, [l], edits=active_w, batch=64)
                cap_f = lm.capture(f_items, [l_end], edits=active_f, batch=64)
                K_raw = cap_w[(l, "a")].reshape(N, m_ctx, -1).mean(1).astype(np.float64)
                h_cur = cap_f[(l_end, "out")].astype(np.float64)
            R_i = (alpha * (z_star - h_cur) / (M - i)).astype(np.float32)
            L_chol, mu_bg = get_precond_chol(l, beta, lam, cache_chol)
            K_use = memit.center_keys(K_raw, rels, mu_bg if center else None)
            Z = memit.solve_with_chol(L_chol, K_use)
            K_eff, G = memit.solve_dual_from_Z(Z, K_use, rho=rho)
            edits[l] = (R_i, K_eff, np.arange(N))
            mu_mat = np.stack([mu_bg[r] for r in rels]).astype(np.float64)
            max_mu_proj = max(max_mu_proj, float(np.abs((mu_mat * K_eff).sum(1)).max()))
            try:
                max_cond_G = max(max_cond_G, float(np.linalg.cond(G)))
            except Exception:
                pass
            max_k_norm = max(max_k_norm, float(np.linalg.norm(K_eff, axis=1).max()))
    else:
        raise ValueError(mode)
    return edits, dict(max_mu_bg_proj=round(max_mu_proj, 5), max_cond_G=round(max_cond_G, 2), max_k_eff_norm=round(max_k_norm, 5))

def eval_groups_fast(lm, E, grps, donor_mu_by_l, cfg, cache_chol, J_by_e, it_by_e, lp_all, leak_base_map, itr_real, fd, b0_real, base_caps=None):
    """Evaluate a config on a set of stack20 groups (dev sweep). Returns metrics dict."""
    q0_hits, para_hits, instack_ent_hits, instack_pair_hits = [], [], [], []
    lk_hits, lk_base = [], []
    col_drops = []
    diags = []
    l_set = cfg["layers"]
    for gi, g in enumerate(grps):
        E_sub = [E[i] for i in g]
        bc = base_caps[gi] if base_caps is not None else None
        edits, dg = solve_group_memit(lm, E_sub, donor_mu_by_l, cfg, cache_chol, base_cap=bc)
        diags.append(dg)
        N = len(g)
        # Recall (q0 + p1..p3) on group
        it_g = [it_by_e[i][q] for i in g for q in range(4)]
        ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
        ed_g = {l: (D, K, ix_g) for l, (D, K, _) in edits.items()}
        tx_g, _, _ = lm.answer(it_g, edits=ed_g, batch=64)
        for pos, i in enumerate(g):
            q0_t = tx_g[4 * pos]
            q0_hits.append(int(hit(q0_t, golds(E[i]))))
            for q in range(1, 4):
                para_hits.append(int(hit(tx_g[4 * pos + q], golds(E[i]))))
            # In-stack wrong-edit leak on q0: does E[i]'s answer contain ANY other same-relation E[j]'s gold?
            others = [j for j in g if j != i and E[j]["relation"] == E[i]["relation"] and dis_golds(E[i], E[j])]
            hits_o = [int(hit(q0_t, golds(E[j]))) for j in others]
            instack_ent_hits.append(int(any(hits_o)))
            instack_pair_hits.extend(hits_o)
        # Held-out leak for this group
        lps = [x for x in lp_all if x[0] == gi]
        if lps:
            it_l = [it_by_e[j][0] for _, _, j in lps]
            ix_l = np.repeat(np.arange(N)[None, :], len(it_l), 0)
            ed_l = {l: (D, K, ix_l) for l, (D, K, _) in edits.items()}
            tx_l, _, _ = lm.answer(it_l, edits=ed_l, batch=64)
            for t, (_, i, j) in zip(tx_l, lps):
                lk_hits.append(int(hit(t, golds(E[i]))))
                lk_base.append(int(leak_base_map[(i, j)]))
        # Collateral on real_dev (all 100 facts)
        ix_r = np.repeat(np.arange(N)[None, :], len(itr_real), 0)
        ed_r = {l: (D, K, ix_r) for l, (D, K, _) in edits.items()}
        tx_r, _, _ = lm.answer(itr_real, edits=ed_r, batch=64)
        h_r = np.array([hit(t, golds(f), True) for t, f in zip(tx_r, fd)], int)
        col_drops.append(100.0 * float((b0_real - h_r).mean()))
    return dict(
        q0=round(100.0 * float(np.mean(q0_hits)), 2),
        para=round(100.0 * float(np.mean(para_hits)), 2),
        leak_heldout=round(100.0 * float(np.mean(lk_hits)), 2) if lk_hits else 0.0,
        leak_heldout_rise=round(100.0 * float(np.mean(np.array(lk_hits) - np.array(lk_base))), 2) if lk_hits else 0.0,
        leak_instack_ent=round(100.0 * float(np.mean(instack_ent_hits)), 2),
        leak_instack_pair=round(100.0 * float(np.mean(instack_pair_hits)), 2) if instack_pair_hits else 0.0,
        collateral=round(float(np.mean(col_drops)), 2),
        collateral_worst=round(float(np.max(col_drops)), 2),
        max_mu_bg_proj=max(d["max_mu_bg_proj"] for d in diags),
        max_cond_G=max(d["max_cond_G"] for d in diags),
        max_k_eff_norm=max(d["max_k_eff_norm"] for d in diags),
    )

def load_donor_means(lm, don, lays):
    d = lm.capture([lm.ids(fill("Fact: {X}", f["subject"]), f["subject"]) for f in don], lays, batch=64)
    rel = np.array([f["relation"] for f in don])
    obj = np.array([f["object"] for f in don])
    mu = {}
    for l in lays:
        X = d[(l, "out")]
        mu[l] = {}
        for r, o in sorted(set(zip(rel.tolist(), obj.tolist()))):
            mu[l][(r, o)] = X[(rel == r) & (obj == o)].mean(0).astype(np.float32)
    return mu

def save_donor_means(mu, path):
    keys = sorted(mu[next(iter(mu))].keys())
    arrays = {"keys": np.array([[r, o] for r, o in keys], dtype=object)}
    for l, d in mu.items():
        arrays[f"mu_{l}"] = np.stack([d[k] for k in keys])
    np.savez(path, **arrays)

def load_donor_means_npz(path):
    z = np.load(path, allow_pickle=True)
    keys = [(str(r), str(o)) for r, o in z["keys"]]
    out = {}
    for name in z.files:
        if name.startswith("mu_"):
            l = int(name[3:])
            arr = z[name]
            out[l] = {k: arr[i] for i, k in enumerate(keys)}
    return out

def phase_prep():
    OUT.mkdir(exist_ok=True)
    STATS.mkdir(exist_ok=True)
    dev, B, F, don = load_data("dev")
    neu = neutral_texts()
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        # 1. C_neu over neutral prose in two small layer chunks to keep Metal peak << 18 GB
        nt = 0
        for l_chunk in (L_ALL[:4], L_ALL[4:]):
            C_part, nt = lm.second_moment(neu, l_chunk, batch=16)
            for l in l_chunk:
                np.save(STATS / f"C_neu_{l}.npy", C_part.pop(l).astype(np.float32))
            del C_part
            clear()
            say(f"saved C_neu chunk {l_chunk} ({len(neu)} sentences, {nt} tokens) {mem()}")
        # 2. C_bg and mu_bg from disjoint fact-free bg_entities
        bg_items = [lm.ids(fill(c, b["name"]), b["name"]) for b in B for c in WRITE_CTX]
        bg_cap = lm.capture(bg_items, L_ALL, batch=64)
        n_bg, m_ctx = len(B), len(WRITE_CTX)
        bg_rels = np.array([b["relation"] for b in B])
        for l in L_ALL:
            A_bg = bg_cap[(l, "a")].astype(np.float64)
            C_bg = (A_bg.T @ A_bg) / A_bg.shape[0]
            np.save(STATS / f"C_bg_{l}.npy", C_bg.astype(np.float32))
            A_mean = A_bg.reshape(n_bg, m_ctx, -1).mean(1)
            mu_bg = {rel: A_mean[bg_rels == rel].mean(0).astype(np.float32) for rel in sorted(T)}
            np.savez(STATS / f"mu_bg_{l}.npz", **mu_bg)
        del bg_cap
        clear()
        say(f"saved C_bg and mu_bg ({n_bg} bg entities x {m_ctx} ctx) {mem()}")
        # Save C_neu chunked already; clear cache before donor_mu
        clear()
        d_mu = load_donor_means(lm, don, L_ALL)
        save_donor_means(d_mu, STATS / "donor_mu.npz")
        say(f"saved donor_mu.npz ({len(don)} donors) {mem()}")
        # 4. real_dev baseline
        fd = [f for f in F if f["split"] == "dev"]
        itr = [lm.ids(realq(f), f["subject"]) for f in fd]
        b0_tx = lm.answer(itr, batch=64)[0]
        b0_hit = [int(hit(t, golds(f), True)) for t, f in zip(b0_tx, fd)]
        json.dump(dict(txt=b0_tx, hit=b0_hit, acc=float(np.mean(b0_hit))), open(STATS / "real_dev_base.json", "w"))
        say(f"saved real_dev baseline acc={np.mean(b0_hit):.3f}")
        assert lm.weight_hash() == w0, "Phi weight changed in prep!"
        json.dump(dict(n_neu_sentences=len(neu), n_neu_tokens=int(nt), n_bg=n_bg, weight_hash=w0, layers=L_ALL),
                  open(STATS / "meta.json", "w"), indent=1)
    say("PREP DONE")

def cfg_key(c):
    return json.dumps({k: c[k] for k in ("layers", "mode", "center", "beta", "lam", "rho", "alpha")}, sort_keys=True)

def build_coarse_grid():
    """Focused, high-signal coarse grid over windows, mode, center, beta, rho, alpha."""
    if SM:
        return [
            dict(stage="smoke", layers=[6, 7, 8, 9], mode="static", center=True, beta=10.0, lam=0.01, rho=0.1, alpha=1.5),
            dict(stage="smoke", layers=[6, 7, 8, 9], mode="iterative", center=True, beta=10.0, lam=0.01, rho=0.1, alpha=1.5),
        ]
    grid = []
    # Phase A: static across all 6 windows x beta in {0, 10, 50, 200} (center=True for beta>0) + center ablation
    for w in WINDOWS:
        grid.append(dict(stage="coarse", layers=w, mode="static", center=False, beta=0.0, lam=0.01, rho=0.1, alpha=1.5))
        for beta in (10.0, 50.0, 200.0):
            grid.append(dict(stage="coarse", layers=w, mode="static", center=True, beta=beta, lam=0.01, rho=0.1, alpha=1.5))
        # Center=False ablation at beta=50
        grid.append(dict(stage="coarse", layers=w, mode="static", center=False, beta=50.0, lam=0.01, rho=0.1, alpha=1.5))
    # Phase B: iterative on 4 representative windows (4-layer & 6-layer)
    for w in ([5, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 10], [6, 7, 8, 9, 10, 11]):
        for beta in (10.0, 50.0, 200.0):
            grid.append(dict(stage="coarse", layers=w, mode="iterative", center=True, beta=beta, lam=0.01, rho=0.1, alpha=1.0))
            grid.append(dict(stage="coarse", layers=w, mode="iterative", center=True, beta=beta, lam=0.01, rho=0.1, alpha=1.5))
    return grid

def build_refine_grid(rows):
    """Refinement around top 2 windows from coarse sweep (both modes represented)."""
    if SM:
        return []
    def score(r):
        return r["q0"] - 8.0 * max(0.0, r["leak_heldout"] - 2.5) - 8.0 * max(0.0, r["leak_instack_ent"] - 2.5) - 8.0 * max(0.0, r["collateral"] - 2.5)
    ranked = sorted(rows, key=score, reverse=True)
    top_wins = []
    for r in ranked:
        if r["layers"] not in top_wins:
            top_wins.append(r["layers"])
        if len(top_wins) >= 2:
            break
    grid = []
    seen = {cfg_key(r) for r in rows}
    for w in top_wins:
        for mode in ("static", "iterative"):
            for beta in (10.0, 50.0, 200.0):
                for lam in (0.001, 0.01, 0.1):
                    for rho in (0.05, 0.1, 0.25, 0.5, 1.0):
                        for alpha in (0.75, 1.0, 1.25, 1.5, 2.0):
                            if lam != 0.01 and not (beta == 50.0 and rho == 0.25 and alpha in (1.0, 1.25)):
                                continue
                            if beta != 50.0 and not (rho in (0.1, 0.25) and alpha in (1.0, 1.25) and lam == 0.01):
                                continue
                            if rho not in (0.1, 0.25) and not (beta == 50.0 and alpha in (1.0, 1.25) and lam == 0.01):
                                continue
                            c = dict(stage="refine", layers=w, mode=mode, center=True, beta=beta, lam=lam, rho=rho, alpha=alpha)
                            if cfg_key(c) not in seen:
                                seen.add(cfg_key(c))
                                grid.append(c)
    return grid

def select_best(rows, mode_filter=None):
    cand = [r for r in rows if (mode_filter is None or r["mode"] == mode_filter)]
    if not cand:
        return None
    p1 = [r for r in cand if r["leak_heldout"] < 2.5 and r["leak_instack_ent"] < 2.5 and r["collateral"] < 2.5]
    if p1:
        return max(p1, key=lambda r: (r["q0"], r["para"], -r["collateral"]))
    p2 = [r for r in cand if r["leak_heldout"] < 3.0 and r["leak_instack_ent"] < 3.0 and r["collateral"] < 3.0]
    if p2:
        return max(p2, key=lambda r: (r["q0"], r["para"], -r["collateral"]))
    return max(cand, key=lambda r: (r["q0"] - 5.0 * max(0.0, max(r["leak_heldout"], r["leak_instack_ent"]) - 3.0) - 5.0 * max(0.0, r["collateral"] - 3.0), r["para"]))

def eval_static_cached(lm, E, grps, donor_mu_by_l, cfg, z_cache, base_caps, it_by_e, lp_all, leak_base_map, itr_real, fd, b0_real):
    """Ultra-fast exact float64 static MEMIT eval using precomputed Z = K_c @ C0^{-1} (zero extra RAM/Cholesky)."""
    lays = cfg["layers"]
    M = len(lays)
    l_end = lays[-1]
    beta, lam, rho, alpha, center = cfg["beta"], cfg["lam"], cfg["rho"], cfg["alpha"], cfg["center"]
    q0_hits, para_hits, instack_ent_hits, instack_pair_hits = [], [], [], []
    lk_hits, lk_base, col_drops = [], [], []
    max_mu_proj, max_cond_G, max_k_norm = 0.0, 0.0, 0.0
    for gi, g in enumerate(grps):
        N = len(g)
        rels = [E[i]["relation"] for i in g]
        z_star = np.stack([donor_mu_by_l[l_end][(E[i]["relation"], E[i]["object"])] for i in g]).astype(np.float64)
        _, cap_f = base_caps[gi]
        h0 = cap_f[(l_end, "out")].astype(np.float64)
        R_share = ((alpha / M) * (z_star - h0)).astype(np.float32)
        edits = {}
        for l in lays:
            Z_all, K_all, mu_bg = z_cache[(l, float(beta), float(lam), bool(center))]
            Z = Z_all[g]
            K_use = K_all[g]
            K_eff, G = memit.solve_dual_from_Z(Z, K_use, rho=rho)
            edits[l] = (R_share, K_eff, np.arange(N))
            mu_mat = np.stack([mu_bg[r] for r in rels]).astype(np.float64)
            max_mu_proj = max(max_mu_proj, float(np.abs((mu_mat * K_eff).sum(1)).max()))
            try:
                max_cond_G = max(max_cond_G, float(np.linalg.cond(G)))
            except Exception:
                pass
            max_k_norm = max(max_k_norm, float(np.linalg.norm(K_eff, axis=1).max()))
        it_g = [it_by_e[i][q] for i in g for q in range(4)]
        ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
        tx_g = lm.answer(it_g, edits={l: (D, K, ix_g) for l, (D, K, _) in edits.items()}, batch=64)[0]
        for pos, i in enumerate(g):
            q0_t = tx_g[4 * pos]
            q0_hits.append(int(hit(q0_t, golds(E[i]))))
            for q in range(1, 4):
                para_hits.append(int(hit(tx_g[4 * pos + q], golds(E[i]))))
            others = [j for j in g if j != i and E[j]["relation"] == E[i]["relation"] and dis_golds(E[i], E[j])]
            hs = [int(hit(q0_t, golds(E[j]))) for j in others]
            instack_ent_hits.append(int(any(hs)))
            instack_pair_hits.extend(hs)
        lps = [x for x in lp_all if x[0] == gi]
        if lps:
            it_l = [it_by_e[j][0] for _, _, j in lps]
            ix_l = np.repeat(np.arange(N)[None, :], len(it_l), 0)
            tx_l = lm.answer(it_l, edits={l: (D, K, ix_l) for l, (D, K, _) in edits.items()}, batch=64)[0]
            for t, (_, i, j) in zip(tx_l, lps):
                lk_hits.append(int(hit(t, golds(E[i]))))
                lk_base.append(int(leak_base_map[(i, j)]))
        ix_r = np.repeat(np.arange(N)[None, :], len(itr_real), 0)
        tx_r = lm.answer(itr_real, edits={l: (D, K, ix_r) for l, (D, K, _) in edits.items()}, batch=64)[0]
        h_r = np.array([hit(t, golds(f), True) for t, f in zip(tx_r, fd)], int)
        col_drops.append(100.0 * float((b0_real - h_r).mean()))
    return dict(
        q0=round(100.0 * float(np.mean(q0_hits)), 2),
        para=round(100.0 * float(np.mean(para_hits)), 2),
        leak_heldout=round(100.0 * float(np.mean(lk_hits)), 2) if lk_hits else 0.0,
        leak_heldout_rise=round(100.0 * float(np.mean(np.array(lk_hits) - np.array(lk_base))), 2) if lk_hits else 0.0,
        leak_instack_ent=round(100.0 * float(np.mean(instack_ent_hits)), 2),
        leak_instack_pair=round(100.0 * float(np.mean(instack_pair_hits)), 2) if instack_pair_hits else 0.0,
        collateral=round(float(np.mean(col_drops)), 2),
        collateral_worst=round(float(np.max(col_drops)), 2),
        max_mu_bg_proj=round(max_mu_proj, 5),
        max_cond_G=round(max_cond_G, 2),
        max_k_eff_norm=round(max_k_norm, 5),
    )

def eval_iterative_wave(lm, E, grps, donor_mu_by_l, cfgs_same_win_bl, base_caps, it_by_e, lp_all, leak_base_map, itr_real, fd, b0_real):
    """Solve a wave of iterative configs sharing (layers, beta, lam) with EXACTLY 1 Cholesky factor per layer in RAM."""
    lays = cfgs_same_win_bl[0]["layers"]
    M = len(lays)
    l_end = lays[-1]
    beta, lam = cfgs_same_win_bl[0]["beta"], cfgs_same_win_bl[0]["lam"]
    m_ctx = len(WRITE_CTX)
    w_items_g = [[lm.ids(fill(c, E[i]["name"]), E[i]["name"]) for i in g for c in WRITE_CTX] for g in grps]
    f_items_g = [[lm.ids(fill("Fact: {X}", E[i]["name"]), E[i]["name"]) for i in g] for g in grps]
    z_star_g = [np.stack([donor_mu_by_l[l_end][(E[i]["relation"], E[i]["object"])] for i in g]).astype(np.float64) for g in grps]
    rels_g = [[E[i]["relation"] for i in g] for g in grps]
    # State per (cfg_idx, grp_idx)
    state = {(ci, gi): {} for ci in range(len(cfgs_same_win_bl)) for gi in range(len(grps))}
    diags = {(ci, gi): [0.0, 0.0, 0.0] for ci in range(len(cfgs_same_win_bl)) for gi in range(len(grps))}
    for li_pos, l in enumerate(lays):
        clear()
        C_neu, C_bg, mu_bg = load_layer_stats(l)
        C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
        del C_bg
        L_chol = memit.cholesky_factor(C0)
        del C0, C_neu
        gc.collect()
        for ci, cfg in enumerate(cfgs_same_win_bl):
            rho, alpha, center = cfg["rho"], cfg["alpha"], cfg["center"]
            for gi, g in enumerate(grps):
                N = len(g)
                edits = state[(ci, gi)]
                if li_pos == 0:
                    cap_w, cap_f = base_caps[gi]
                else:
                    ix_w = np.repeat(np.arange(N)[None, :], len(w_items_g[gi]), 0)
                    ix_f = np.repeat(np.arange(N)[None, :], N, 0)
                    cap_w = lm.capture(w_items_g[gi], [l], edits={ll: (D, K, ix_w) for ll, (D, K, _) in edits.items()}, batch=64)
                    cap_f = lm.capture(f_items_g[gi], [l_end], edits={ll: (D, K, ix_f) for ll, (D, K, _) in edits.items()}, batch=64)
                K_raw = cap_w[(l, "a")].reshape(N, m_ctx, -1).mean(1).astype(np.float64)
                h_cur = cap_f[(l_end, "out")].astype(np.float64)
                R_i = (alpha * (z_star_g[gi] - h_cur) / (M - li_pos)).astype(np.float32)
                K_use = memit.center_keys(K_raw, rels_g[gi], mu_bg if center else None)
                Z = memit.solve_with_chol(L_chol, K_use)
                K_eff, G = memit.solve_dual_from_Z(Z, K_use, rho=rho)
                edits[l] = (R_i, K_eff, np.arange(N))
                mu_mat = np.stack([mu_bg[r] for r in rels_g[gi]]).astype(np.float64)
                d = diags[(ci, gi)]
                d[0] = max(d[0], float(np.abs((mu_mat * K_eff).sum(1)).max()))
                try:
                    d[1] = max(d[1], float(np.linalg.cond(G)))
                except Exception:
                    pass
                d[2] = max(d[2], float(np.linalg.norm(K_eff, axis=1).max()))
        del L_chol
        gc.collect()
    # Evaluate all configs in wave
    out = []
    for ci, cfg in enumerate(cfgs_same_win_bl):
        q0_hits, para_hits, instack_ent_hits, instack_pair_hits = [], [], [], []
        lk_hits, lk_base, col_drops = [], [], []
        for gi, g in enumerate(grps):
            N = len(g)
            edits = state[(ci, gi)]
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_g = lm.answer(it_g, edits={l: (D, K, ix_g) for l, (D, K, _) in edits.items()}, batch=64)[0]
            for pos, i in enumerate(g):
                q0_t = tx_g[4 * pos]
                q0_hits.append(int(hit(q0_t, golds(E[i]))))
                for q in range(1, 4):
                    para_hits.append(int(hit(tx_g[4 * pos + q], golds(E[i]))))
                others = [j for j in g if j != i and E[j]["relation"] == E[i]["relation"] and dis_golds(E[i], E[j])]
                hs = [int(hit(q0_t, golds(E[j]))) for j in others]
                instack_ent_hits.append(int(any(hs)))
                instack_pair_hits.extend(hs)
            lps = [x for x in lp_all if x[0] == gi]
            if lps:
                it_l = [it_by_e[j][0] for _, _, j in lps]
                ix_l = np.repeat(np.arange(N)[None, :], len(it_l), 0)
                tx_l = lm.answer(it_l, edits={l: (D, K, ix_l) for l, (D, K, _) in edits.items()}, batch=64)[0]
                for t, (_, i, j) in zip(tx_l, lps):
                    lk_hits.append(int(hit(t, golds(E[i]))))
                    lk_base.append(int(leak_base_map[(i, j)]))
            ix_r = np.repeat(np.arange(N)[None, :], len(itr_real), 0)
            tx_r = lm.answer(itr_real, edits={l: (D, K, ix_r) for l, (D, K, _) in edits.items()}, batch=64)[0]
            h_r = np.array([hit(t, golds(f), True) for t, f in zip(tx_r, fd)], int)
            col_drops.append(100.0 * float((b0_real - h_r).mean()))
        ds = [diags[(ci, gi)] for gi in range(len(grps))]
        out.append(dict(
            q0=round(100.0 * float(np.mean(q0_hits)), 2),
            para=round(100.0 * float(np.mean(para_hits)), 2),
            leak_heldout=round(100.0 * float(np.mean(lk_hits)), 2) if lk_hits else 0.0,
            leak_heldout_rise=round(100.0 * float(np.mean(np.array(lk_hits) - np.array(lk_base))), 2) if lk_hits else 0.0,
            leak_instack_ent=round(100.0 * float(np.mean(instack_ent_hits)), 2),
            leak_instack_pair=round(100.0 * float(np.mean(instack_pair_hits)), 2) if instack_pair_hits else 0.0,
            collateral=round(float(np.mean(col_drops)), 2),
            collateral_worst=round(float(np.max(col_drops)), 2),
            max_mu_bg_proj=round(max(d[0] for d in ds), 5),
            max_cond_G=round(max(d[1] for d in ds), 2),
            max_k_eff_norm=round(max(d[2] for d in ds), 5),
        ))
    return out

def phase_sweep(kind="coarse", chunk_minutes=12.0):
    OUT.mkdir(exist_ok=True)
    dev, B, F, don = load_data("dev")
    grps = [list(range(20))] if SM else make_groups(dev, sz=20, seed=5)
    fd = [f for f in F if f["split"] == "dev"]
    rd_base = json.load(open(STATS / "real_dev_base.json"))
    b0_real = np.array(rd_base["hit"], int)
    d_mu = load_donor_means_npz(STATS / "donor_mu.npz")
    sw_path = OUT / "sweep.jsonl"
    done_rows = [json.loads(l) for l in open(sw_path)] if sw_path.exists() else []
    done_keys = {cfg_key(r) for r in done_rows}
    if kind == "coarse":
        todo = [c for c in build_coarse_grid() if cfg_key(c) not in done_keys]
    elif kind == "refine":
        todo = [c for c in build_refine_grid(done_rows) if cfg_key(c) not in done_keys]
    else:
        raise ValueError(kind)
    say(f"sweep[{kind}]: {len(done_rows)} done, {len(todo)} todo")
    if not todo:
        if kind == "refine" or SM:
            lock_from_sweep(done_rows)
        return
    cache_chol = {}
    with gpu(max_minutes=14.5):
        t_start = time.time()
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J = ask(lm, dev)
        it_by_e = [[lm.ids(p, dev[i]["name"]) for (_, _, p) in J[4 * i:4 * i + 4]] for i in range(len(dev))]
        itr_real = [lm.ids(realq(f), f["subject"]) for f in fd]
        q0_all = [it_by_e[j][0] for j in range(len(dev))]
        tx_base = lm.answer(q0_all, batch=64)[0]
        say("dev unmodified q0:", round(100.0 * np.mean([hit(tx_base[i], golds(dev[i])) for i in range(len(dev))]), 2))
        lp_all = leak_pairs_for_groups(dev, grps, k_per=3, seed=11)
        leak_base_map = {(i, j): int(hit(tx_base[j], golds(dev[i]))) for _, i, j in lp_all}
        # Precompute base captures per group across all L_ALL
        base_caps = []
        for g in grps:
            Es = [dev[i] for i in g]
            wi = [lm.ids(fill(c, e["name"]), e["name"]) for e in Es for c in WRITE_CTX]
            fi = [lm.ids(fill("Fact: {X}", e["name"]), e["name"]) for e in Es]
            base_caps.append((lm.capture(wi, L_ALL, batch=64), lm.capture(fi, L_ALL, batch=64)))

        # 1. Static configs via precomputed Z_all cache (1 Cholesky per (l, beta, lam) total!)
        todo_static = [c for c in todo if c["mode"] == "static"]
        if todo_static:
            all_k_raw = {}
            wi_all = [lm.ids(fill(c, e["name"]), e["name"]) for e in dev for c in WRITE_CTX]
            cap_all = lm.capture(wi_all, L_ALL, batch=64)
            rels_all = [e["relation"] for e in dev]
            for l in L_ALL:
                all_k_raw[l] = cap_all[(l, "a")].reshape(len(dev), len(WRITE_CTX), -1).mean(1).astype(np.float64)
            del cap_all
            clear()
            bl_needed = sorted({(l, float(c["beta"]), float(c["lam"])) for c in todo_static for l in c["layers"]})
            z_cache = {}
            for l, beta, lam in bl_needed:
                clear()
                C_neu, C_bg, mu_bg = load_layer_stats(l)
                C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
                del C_bg
                L_chol = memit.cholesky_factor(C0)
                del C0, C_neu
                gc.collect()
                for center in {bool(c["center"]) for c in todo_static if l in c["layers"] and float(c["beta"]) == beta and float(c["lam"]) == lam}:
                    K_use = memit.center_keys(all_k_raw[l], rels_all, mu_bg if center else None)
                    Z_all = memit.solve_with_chol(L_chol, K_use).astype(np.float32)
                    z_cache[(l, beta, lam, center)] = (Z_all, K_use.astype(np.float32), mu_bg)
                del L_chol
                gc.collect()
            say(f"precomputed {len(z_cache)} static Z slices ({mem()})")
            for idx_c, cfg in enumerate(todo_static):
                if time.time() - t_start > chunk_minutes * 60.0:
                    say(f"chunk budget ({chunk_minutes}m) reached during static after {idx_c}/{len(todo_static)}")
                    break
                tc0 = time.time()
                m = eval_static_cached(lm, dev, grps, d_mu, cfg, z_cache, base_caps, it_by_e, lp_all, leak_base_map, itr_real, fd, b0_real)
                row = {**cfg, **m, "sec": round(time.time() - tc0, 1)}
                jsonl_append(sw_path, row)
                done_rows.append(row)
                say(f"[S {idx_c + 1}/{len(todo_static)}] {row['layers']} c={row['center']} b={row['beta']} l={row['lam']} r={row['rho']} a={row['alpha']} -> q0={row['q0']} para={row['para']} lk_h={row['leak_heldout']} lk_i={row['leak_instack_ent']} col={row['collateral']} ({row['sec']}s)")
            del z_cache
            clear()

        # 2. Iterative configs grouped into waves sharing (layers, beta, lam) -> 1 Cholesky per layer per wave!
        todo_iter = [c for c in todo if c["mode"] == "iterative"]
        if todo_iter and time.time() - t_start <= chunk_minutes * 60.0:
            waves = collections.defaultdict(list)
            for c in todo_iter:
                waves[(tuple(c["layers"]), float(c["beta"]), float(c["lam"]))].append(c)
            w_keys = sorted(waves.keys())
            for wi_idx, wk in enumerate(w_keys):
                if time.time() - t_start > chunk_minutes * 60.0:
                    say(f"chunk budget ({chunk_minutes}m) reached during iter after wave {wi_idx}/{len(w_keys)}")
                    break
                cfgs_w = waves[wk]
                tw0 = time.time()
                ms = eval_iterative_wave(lm, dev, grps, d_mu, cfgs_w, base_caps, it_by_e, lp_all, leak_base_map, itr_real, fd, b0_real)
                for cfg, m in zip(cfgs_w, ms):
                    row = {**cfg, **m, "sec": round((time.time() - tw0) / len(cfgs_w), 1)}
                    jsonl_append(sw_path, row)
                    done_rows.append(row)
                    say(f"[I w{wi_idx + 1}/{len(w_keys)}] {row['layers']} c={row['center']} b={row['beta']} l={row['lam']} r={row['rho']} a={row['alpha']} -> q0={row['q0']} para={row['para']} lk_h={row['leak_heldout']} lk_i={row['leak_instack_ent']} col={row['collateral']} ({row['sec']}s)")
                clear()

        assert lm.weight_hash() == w0, "Phi weight changed in sweep!"
        del cache_chol
        clear()
    if kind == "refine" or SM:
        leftover = [c for c in build_refine_grid(done_rows) if cfg_key(c) not in {cfg_key(r) for r in done_rows}] if kind == "refine" else []
        if not leftover:
            lock_from_sweep(done_rows)

def lock_from_sweep(rows):
    best = select_best(rows)
    best_static = select_best(rows, mode_filter="static")
    payload = dict(locked=best, locked_static=best_static, n_sweep=len(rows))
    json.dump(payload, open(OUT / "locked.json", "w"), indent=1)
    say("LOCKED:", best)
    if best["mode"] == "iterative" and best_static is not None:
        say("LOCKED_STATIC (Amendment 1 #2 diagnostic):", best_static)

def phase_lock():
    sw_path = OUT / "sweep.jsonl"
    rows = [json.loads(l) for l in open(sw_path)]
    lock_from_sweep(rows)

def phase_s0():
    """Single pass on fresh s0 (7 exact groups of 20 = 140 entities). ZERO Qwen3 loads."""
    assert not SM, "phase_s0 refused in --smoke mode!"
    lk = json.load(open(OUT / "locked.json"))
    cfg = lk["locked"]
    cfg_static = lk.get("locked_static")
    # Save code hashes before opening s0
    hashes = {fn: fsha(H / fn) for fn in ("SPEC.md", "splits.json", "common.py", "engine.py", "memit.py", "stage0.py")}
    hashes["locked.json"] = fsha(OUT / "locked.json")
    (OUT / "code_hashes_stage0.txt").write_text("\n".join(f"{v}  {k}" for k, v in hashes.items()) + "\n")

    E, B, F, don = load_data("s0")
    assert len(E) == 140, len(E)
    ft = [f for f in F if f["split"] == "test"]
    grps20 = make_groups(E, sz=20, seed=5)
    assert len(grps20) == 7 and all(len(g) == 20 for g in grps20)
    grps5 = make_groups(E, sz=5, seed=5)
    at = {e["id"]: i for i, e in enumerate(E)}
    wr = np.array([at[e["wrong_id"]] for e in E])
    d_mu = load_donor_means_npz(STATS / "donor_mu.npz")
    cache_chol = {}

    raw_rows, leak_rows, col_rows = [], [], []
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J = ask(lm, E)
        it = [lm.ids(p, E[i]["name"]) for i, _, p in J]
        it_by_e = [it[4 * i:4 * i + 4] for i in range(len(E))]
        itr = [lm.ids(realq(f), f["subject"]) for f in ft]
        b_real_tx = lm.answer(itr, batch=64)[0]
        ok_real = np.array([hit(t, golds(f), True) for t, f in zip(b_real_tx, ft)], int)
        say("s0 real_test unedited acc:", round(100.0 * ok_real.mean(), 2))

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

        # 1. Unmodified floor & English explanation ceiling
        tx_un, gn_un, _ = lm.answer(it, batch=64)
        log_rec("unmodified", list(range(len(E))), tx_un, gn_un)
        un_q0 = {i: tx_un[4 * i] for i in range(len(E))}
        told_it = [lm.ids(fill(T[E[i]["relation"]]["told"], E[i]["name"], E[i]["object"]) + "\n" + p, E[i]["name"]) for i, _, p in J]
        tx_en, gn_en, _ = lm.answer(told_it, batch=64)
        log_rec("english_explanation", list(range(len(E))), tx_en, gn_en)
        say("unmodified & english_explanation done")

        # 2. Primary: memit_stack20 — batched layer-by-layer (1 Cholesky per layer = ~55s instead of 324s!)
        lp20 = leak_pairs_for_groups(E, grps20, k_per=3, seed=11)
        m_ctx = len(WRITE_CTX)
        def run_stack20_cfg(arm, c, do_real=False, do_controls=False, do_leak=True, do_col=True):
            diags, col_d, r_mism = [], [], []
            rng_c = np.random.default_rng(7)
            lays = c["layers"]
            M_c = len(lays)
            l_end_c = lays[-1]
            rels_g = [[E[i]["relation"] for i in g] for g in grps20]
            z_star_g = [np.stack([d_mu[l_end_c][(E[i]["relation"], E[i]["object"])] for i in g]).astype(np.float64) for g in grps20]
            # Flatten all 7 groups into single batched captures per layer (140*6=840 write items, 140 fact items)
            flat_pos = [(gi, pos, i) for gi, g in enumerate(grps20) for pos, i in enumerate(g)]
            w_all = [lm.ids(fill(ctx, E[i]["name"]), E[i]["name"]) for _, _, i in flat_pos for ctx in WRITE_CTX]
            f_all = [lm.ids(fill("Fact: {X}", E[i]["name"]), E[i]["name"]) for _, _, i in flat_pos]
            w_grp_of = np.array([gi for gi, _, _ in flat_pos for _ in WRITE_CTX])
            f_grp_of = np.array([gi for gi, _, _ in flat_pos])
            # Build group edit dicts layer-by-layer (1 Cholesky per layer total!)
            edits_by_g = [{} for _ in grps20]
            dg_by_g = [[0.0, 0.0, 0.0] for _ in grps20]
            static_cap_w = None
            static_cap_f = None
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
                    mm = sum(hit(x, golds(Es[k // 4])) != hit(y, golds(Es[k // 4])) for k, (x, y) in enumerate(zip(tx_g, tx_d)))
                    r_mism.append(int(mm))
                if do_leak:
                    lps = [x for x in lp20 if x[0] == gi]
                    it_l = [it_by_e[j][0] for _, _, j in lps]
                    ix_l = np.repeat(np.arange(N)[None, :], len(it_l), 0)
                    ed_l = {l: (D, K, ix_l) for l, (D, K, _) in edits.items()}
                    tx_l, gn_l, _ = lm.answer(it_l, edits=ed_l, batch=64)
                    for t, g_val, (_, i, j) in zip(tx_l, gn_l, lps):
                        leak_rows.append(dict(arm=arm, kind="heldout", group=gi, id=E[i]["id"], asked=E[j]["id"],
                                              relation=E[i]["relation"], cluster=E[i]["cluster"], prompt=J[4 * j][2],
                                              golds=golds(E[i]), got=t, got_unedited=un_q0[j], gain=round(float(g_val), 4),
                                              hit=int(hit(t, golds(E[i]))), hit_unedited=int(hit(un_q0[j], golds(E[i])))))
                if do_col:
                    ix_r = np.repeat(np.arange(N)[None, :], len(itr), 0)
                    ed_r = {l: (D, K, ix_r) for l, (D, K, _) in edits.items()}
                    tx_r, _, gm_r = lm.answer(itr, edits=ed_r, batch=64)
                    col_d.append(log_col(arm, f"{arm}-g{gi}", tx_r, gm_r))
                if do_controls:
                    lps = [x for x in lp20 if x[0] == gi]
                    seen_i, we_pairs = set(), []
                    for _, i, j in lps:
                        if i not in seen_i:
                            seen_i.add(i); we_pairs.append((i, j))
                    if we_pairs:
                        it_we = [it_by_e[j][q] for _, j in we_pairs for q in range(4)]
                        ix_we = np.repeat(np.arange(N)[None, :], len(it_we), 0)
                        ed_we = {l: (D, K, ix_we) for l, (D, K, _) in edits.items()}
                        tx_we, gn_we, _ = lm.answer(it_we, edits=ed_we, batch=64)
                        log_rec("stack20_wrong_entity", [i for i, _ in we_pairs], tx_we, gn_we, grp_id=gi,
                                prompt_indices=[j for _, j in we_pairs])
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
                    ed_sw = {l: (D[perm], K, ix_g) for l, (D, K, _) in edits.items()}
                    tx_sw, gn_sw, _ = lm.answer(it_g, edits=ed_sw, batch=64)
                    log_rec("stack20_wrong_value_swap", g, tx_sw, gn_sw, grp_id=gi, other_idx_map=swap_map)
            return diags, col_d, r_mism

        diags20, col20, mism20 = run_stack20_cfg("memit_stack20", cfg, do_real=True, do_controls=True, do_leak=True, do_col=True)
        say("memit_stack20 done; col mean=", round(float(np.mean(col20)), 2), "real_weight_mismatches=", mism20)

        # Amendment 1 #2: diagnostic static arm if iterative won on dev
        if cfg["mode"] == "iterative" and cfg_static is not None:
            diags_st, col_st, _ = run_stack20_cfg("memit_static_stack20", cfg_static, do_real=False, do_controls=False, do_leak=True, do_col=True)
            say("memit_static_stack20 (diag) done; col mean=", round(float(np.mean(col_st)), 2))

        # 3. Single-edit memit_single (N=1) batched layer-by-layer (EXACTLY 1 Cholesky per layer = ~15s instead of 28m!)
        single_lays = cfg["layers"]
        M_s = len(single_lays)
        l_end_s = single_lays[-1]
        n_E = len(E)
        rels_E = [e["relation"] for e in E]
        z_star_E = np.stack([d_mu[l_end_s][(e["relation"], e["object"])] for e in E]).astype(np.float64)
        w_all_E = [lm.ids(fill(c, e["name"]), e["name"]) for e in E for c in WRITE_CTX]
        f_all_E = [lm.ids(fill("Fact: {X}", e["name"]), e["name"]) for e in E]
        m_ctx = len(WRITE_CTX)
        single_by_l = {}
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
                cap_w_cur, cap_f_cur = cap_w0, cap_f0
            else:
                ix_w = np.repeat(np.arange(n_E), m_ctx)[:, None]
                ix_f = np.arange(n_E)[:, None]
                cap_w_cur = lm.capture(w_all_E, [l], edits={ll: (D, K, ix_w) for ll, (D, K) in single_by_l.items()}, batch=64)
                cap_f_cur = lm.capture(f_all_E, [l_end_s], edits={ll: (D, K, ix_f) for ll, (D, K) in single_by_l.items()}, batch=64)
            K_raw = cap_w_cur[(l, "a")].reshape(n_E, m_ctx, -1).mean(1).astype(np.float64)
            h_cur = cap_f_cur[(l_end_s, "out")].astype(np.float64)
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
        # Plain-summed stack20 from single_by_l
        for gi, g in enumerate(grps20):
            N = len(g)
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.tile(np.array(g)[None, :], (len(it_g), 1))
            ed_sum = {l: (D, K, ix_g) for l, (D, K) in single_by_l.items()}
            tx_s, gn_s, _ = lm.answer(it_g, edits=ed_sum, batch=64)
            log_rec("memit_single_sum", g, tx_s, gn_s, grp_id=gi)
            ix_r = np.tile(np.array(g)[None, :], (len(itr), 1))
            tx_r, _, gm_r = lm.answer(itr, edits={l: (D, K, ix_r) for l, (D, K) in single_by_l.items()}, batch=64)
            log_col("memit_single_sum", f"memit_single_sum-g{gi}", tx_r, gm_r)
        say("memit_single_sum done")
        del single_by_l, cap_w0, cap_f0
        clear()

        # 4. memit_stack5 (28 groups) — batched layer-by-layer (1 Cholesky & fast per-layer capture!)
        st5_by_g = [{} for _ in grps5]
        flat5 = [(gi, pos, i) for gi, g in enumerate(grps5) for pos, i in enumerate(g)]
        w5_all = [lm.ids(fill(ctx, E[i]["name"]), E[i]["name"]) for _, _, i in flat5 for ctx in WRITE_CTX]
        f5_all = [lm.ids(fill("Fact: {X}", E[i]["name"]), E[i]["name"]) for _, _, i in flat5]
        w5_grp = np.array([gi for gi, _, _ in flat5 for _ in WRITE_CTX])
        f5_grp = np.array([gi for gi, _, _ in flat5])
        st5_pos = {i: (gi, pos) for gi, pos, i in flat5}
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
                # Pack all 28 groups into ONE capture call (m=5 cols each)
                ed5_w, ed5_f = {}, {}
                for ll in st5_by_g[0]:
                    Dl = np.concatenate([st5_by_g[gi][ll][0] for gi in range(len(grps5))], axis=0)
                    Kl = np.concatenate([st5_by_g[gi][ll][1] for gi in range(len(grps5))], axis=0)
                    offs_w = np.stack([5 * w5_grp + k for k in range(5)], axis=1)
                    offs_f = np.stack([5 * f5_grp + k for k in range(5)], axis=1)
                    ed5_w[ll] = (Dl, Kl, offs_w)
                    ed5_f[ll] = (Dl, Kl, offs_f)
                cw5_l = lm.capture(w5_all, [l], edits=ed5_w, batch=64)[(l, "a")]
                cf5_l = lm.capture(f5_all, [l_end_s], edits=ed5_f, batch=64)[(l_end_s, "out")]
            for gi, g in enumerate(grps5):
                N = len(g)
                wm = np.where(w5_grp == gi)[0]
                fm = np.where(f5_grp == gi)[0]
                K_raw = cw5_l[wm].reshape(N, m_ctx, -1).mean(1).astype(np.float64)
                h_cur = cf5_l[fm].astype(np.float64)
                z_g = z_star_E[g]
                denom = M_s if cfg["mode"] == "static" else (M_s - li_pos)
                R_l = (cfg["alpha"] * (z_g - h_cur) / denom).astype(np.float32)
                K_use = memit.center_keys(K_raw, [rels_E[i] for i in g], mu_bg if cfg["center"] else None)
                Z = memit.solve_with_chol(L_chol, K_use)
                K_eff, _ = memit.solve_dual_from_Z(Z, K_use, rho=cfg["rho"])
                st5_by_g[gi][l] = (R_l, K_eff)
            del L_chol
            gc.collect()
        del cw5_0, cf5_0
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
        del st5_by_g
        clear()
        say("memit_stack5 done")

        # 5. Thread 3 baseline: single_layer_t3 (L8, lam=0.001, alpha=2, beta=0, center=False, rho=0) — 1 Cholesky total!
        clear()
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
        # Single
        tx_t1, gn_t1, _ = lm.answer(it, edits={8: (t3_D, t3_K, ix1_all)}, batch=64)
        log_rec("single_layer_t3_single", list(range(n_E)), tx_t1, gn_t1)
        # stack20 sum & joint
        for gi, g in enumerate(grps20):
            N = len(g)
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.tile(np.array(g)[None, :], (len(it_g), 1))
            tx_s, gn_s, _ = lm.answer(it_g, edits={8: (t3_D, t3_K, ix_g)}, batch=64)
            log_rec("single_layer_t3_stack20_sum", g, tx_s, gn_s, grp_id=gi)
            ix_r = np.tile(np.array(g)[None, :], (len(itr), 1))
            tx_r, _, gm_r = lm.answer(itr, edits={8: (t3_D, t3_K, ix_r)}, batch=64)
            log_col("single_layer_t3_stack20_sum", f"t3_sum-g{gi}", tx_r, gm_r)
            # joint (Thread 3 formula: solve(Z[g] @ K[g].T, Z[g]))
            Kj_g = np.linalg.solve(Z8[g] @ K8[g].T, Z8[g]).astype(np.float32)
            ix_j = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_j, gn_j, _ = lm.answer(it_g, edits={8: (t3_D[g], Kj_g, ix_j)}, batch=64)
            log_rec("single_layer_t3_stack20_joint", g, tx_j, gn_j, grp_id=gi)
            ix_rj = np.repeat(np.arange(N)[None, :], len(itr), 0)
            tx_rj, _, gm_rj = lm.answer(itr, edits={8: (t3_D[g], Kj_g, ix_rj)}, batch=64)
            log_col("single_layer_t3_stack20_joint", f"t3_joint-g{gi}", tx_rj, gm_rj)
        say("single_layer_t3 baselines done")

        assert lm.weight_hash() == w0, "Phi weight changed during s0!"
        del cache_chol
        clear()

    # Save raw JSONLs and compute audited verdict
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

    arms_list = sorted({x["arm"] for x in raw_rows})
    arms_out = {a: arm_stats(a) for a in arms_list}
    m20 = arms_out["memit_stack20"]
    m20r = arms_out["memit_stack20_real_weights"]
    lk_h20 = heldout_leak("memit_stack20")
    lk_i20 = instack_leak("memit_stack20")
    col_20 = col_summary("memit_stack20")
    ctrl_best_q0 = max(arms_out[a]["q0"][0] for a in ("unmodified", "stack20_wrong_entity", "stack20_random_value"))
    # Cluster bootstrap margin for memit_stack20 q0 vs max(unmodified, random_value) on exact 140 items
    def margin_q0():
        by = {}
        ctrls = ("unmodified", "stack20_random_value", "stack20_wrong_entity")
        id_sets = [set(x["id"] for x in raw_rows if x["arm"] == a and x["query"] == "q0") for a in ("memit_stack20",) + ctrls]
        common_ids = sorted(set.intersection(*id_sets))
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
        return [round(float(v), 1) for v in (100.0 * (pt[0] - pt[1:].max()), *np.percentile(100.0 * (f[0] - f[1:].max(0)), [2.5, 97.5]))]

    mq0 = margin_q0()
    swap_rs = [x for x in raw_rows if x["arm"] == "stack20_wrong_value_swap"]
    follows_swap = round(100.0 * float(np.mean([x["hit_other"] for x in swap_rs])), 2)
    conds = dict(
        q0_ge_60=bool(m20["q0"][0] >= 60.0 and m20r["q0"][0] >= 60.0),
        leak_heldout_lt_3=bool(lk_h20["edited"] < 3.0),
        leak_instack_lt_3=bool(lk_i20["ent_edited"] < 3.0),
        collateral_lt_3=bool(col_20["mean"] < 3.0),
        margin_ci_gt_0=bool(mq0[1] > 0.0 and m20["q0"][0] > ctrl_best_q0),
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
        leak_instack_static=instack_leak("memit_static_stack20") if "memit_static_stack20" in arms_out else None,
        collateral={a: col_summary(a) for a in sorted({x["arm"] for x in col_rows})},
        margin_q0_vs_ctrls=mq0,
        follows_other_value_swap=follows_swap,
        real_weight_grade_mismatches=mism20,
        diag_stack20=diags20,
        unedited_real_acc=round(100.0 * float(ok_real.mean()), 2),
        phi_weights_unchanged=True,
    )
    json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1)
    say("STAGE 0 VERDICT:", json.dumps(verdict, indent=1))

if __name__ == "__main__":
    ph = sys.argv[1]
    if ph == "prep":
        phase_prep()
    elif ph == "sweep_coarse":
        phase_sweep("coarse", chunk_minutes=12.0)
    elif ph == "sweep_refine":
        phase_sweep("refine", chunk_minutes=12.0)
    elif ph == "lock":
        phase_lock()
    elif ph == "s0":
        phase_s0()
    else:
        raise ValueError(f"Unknown phase: {ph}")
