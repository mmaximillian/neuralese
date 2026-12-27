"""Stage 1: Multi-layer Qwen3-4B -> Phi-4-mini portable memory cartridges (ZERO gradients on either model).
Separate single-model phases (strictly ONE local model in RAM at a time; cache=2GB, mem=16GB, <18GB watchdog):
  qdev  Qwen3-4B: capture neutral prose + bg pairs, Qwen dev writes, Qwen dev recall (never opens s1)
  phin  Phi-4-mini: capture matched neutral prose + bg pairs on P=[5..11] (never opens s1)
  fit   CPU ONLY (no GPU lock): fit prose_only & prose_plus_bg x ridge_scaled & rotation, hash maps
  pdev  Phi-4-mini: sweep Qwen anchors/windows/maps/routes/center/alpha/beta on dev, lock ONE config + maps_sha256
  qs1   Qwen3-4B: verify frozen hashes, open s1 once, write Qwen s1 edits + Qwen s1 recall
  ps1   Phi-4-mini: verify frozen hashes, test s1 once (single, stack5, stack20, real weights, controls, matched-alpha hybrids)
"""
import collections, gc, json, os, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from common import *
from engine import *
import memit
from stage0 import make_groups, jsonl_write, ask, dis_golds, leak_pairs_for_groups, single_leak_pairs, neutral_texts

S0_STATS = H / "results_stage0/stats"
OUT = H / "results_stage1"
MAPS = OUT / "maps"
DATA = OUT / "cache"

P_ALL = [5, 6, 7, 8, 9, 10, 11]
P_WINS = {4: [5, 6, 7, 8], 6: [6, 7, 8, 9, 10, 11]}
Q_ENDS = [11, 14, 17, 20, 23, 26]
Q_ALL = list(range(6, 27))                     # 21 layers: covers M=4 & M=6 for all 6 anchors
A_Q_ENDS = [11, 17, 23]                        # M=4 route='a' ablation anchors
A_Q_LAYS = sorted({l for qe in A_Q_ENDS for l in range(qe - 3, qe + 1)})
A_P_LAYS = [5, 6, 7, 8]
KINDS = ("ridge_scaled", "rotation")
CORPORA = ("prose_only", "prose_plus_bg")
MAXP = 16000
MAXP_A = 12000
HELD_PROSE = 1600
HELD_BG_NAMES = 24                             # 24/120 bg names held out strictly for map quality
CONTROLS = ("unmodified", "random_rotated", "random_value_true_key", "wrong_entity")

def q_win(q_end, M):
    return list(range(q_end - M + 1, q_end + 1))

def check_frozen():
    j = json.load(open(OUT / "maps_sha256.json"))
    for f, h in j.items():
        assert fsha(MAPS / f) == h, f"map tampered after hash: {f}"
    lk = json.load(open(OUT / "locked.json"))
    assert lk["maps_sha256"] == j, "locked.json maps_sha256 mismatch"
    return lk["locked"]

def word_end_pairs(tq, tp, texts, maxp=MAXP, seed=1):
    """(sent_idx, qwen_tok_pos, phi_tok_pos) where both tokenizers end a token at a word end."""
    R = []
    for i, x in enumerate(texts):
        o = [{b: j for j, (a, b) in enumerate(t(x, return_offsets_mapping=True)["offset_mapping"]) if j > 0 and b > a}
             for t in (tq, tp)]
        for c in sorted(set(o[0]) & set(o[1])):
            if x[c - 1].isalnum() and (c == len(x) or not x[c].isalnum()):
                R.append((i, o[0][c], o[1][c]))
    R = np.array(R, dtype=np.int32)
    rng = np.random.default_rng(seed)
    return R if len(R) <= maxp else R[np.sort(rng.permutation(len(R))[:maxp])]

def bg_name_pairs(tq, tp, B):
    """Neutral carrier sentences for disjoint fact-free bg_entities.jsonl.
    Returns (texts, pairs_array[sent, q_pos, p_pos], bg_entity_idx_per_pair)."""
    texts, pairs, bg_idx = [], [], []
    for bi, b in enumerate(B):
        for ctx in BG_CTX:
            txt = fill(ctx, b["name"])
            end = txt.lower().rindex(b["name"].lower()) + len(b["name"])
            oq = tq(txt, return_offsets_mapping=True)["offset_mapping"]
            op = tp(txt, return_offsets_mapping=True)["offset_mapping"]
            pq = max(i for i, (x, y) in enumerate(oq) if x < end and y > x)
            pp = max(i for i, (x, y) in enumerate(op) if x < end and y > x)
            pairs.append((len(texts), pq, pp))
            bg_idx.append(bi)
            texts.append(txt)
    return texts, np.array(pairs, dtype=np.int32), np.array(bg_idx, dtype=np.int32)

def fit_map(X, Y, kind, weights=None):
    """Weighted least-squares ridge_scaled or Procrustes rotation with single variance-matching scale."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if weights is None:
        w = np.ones(len(X), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = w.sum()
    mx_ = (w[:, None] * X).sum(0) / w_sum
    my = (w[:, None] * Y).sum(0) / w_sum
    Xc = X - mx_
    Yc = Y - my
    sw = np.sqrt(w)[:, None]
    Xw = Xc * sw
    Yw = Yc * sw
    if kind == "ridge_scaled":
        G = (Xw.T @ Xw)
        lam = 0.1 * float(np.trace(G)) / len(G)
        G[np.diag_indices(len(G))] += lam
        W = np.linalg.solve(G, Xw.T @ Yw)
    elif kind == "rotation":
        U, _, Vt = np.linalg.svd((Xw.T @ Yw).astype(np.float32), full_matrices=False)
        W = (U @ Vt).astype(np.float64)
    else:
        raise ValueError(kind)
    pred_w = Xw @ W
    denom = float((pred_w ** 2).sum())
    if denom > 0:
        W *= float(np.sqrt((Yw ** 2).sum() / denom))
    return dict(W=W.astype(np.float32), mx=mx_.astype(np.float32), my=my.astype(np.float32))

def apply_map(M, x, linear=False):
    x = np.asarray(x, dtype=np.float32)
    return x @ M["W"] if linear else (x - M["mx"]) @ M["W"] + M["my"]

def map_fname(space, q_l, p_l, corpus, kind):
    return f"map_{space}_q{q_l}_p{p_l}_{corpus}_{kind}.npz"

def load_map(space, q_l, p_l, corpus, kind):
    z = np.load(MAPS / map_fname(space, q_l, p_l, corpus, kind))
    return dict(W=z["W"], mx=z["mx"], my=z["my"])

def load_phi_stats(l):
    C_neu = np.load(S0_STATS / f"C_neu_{l}.npy").astype(np.float64)
    C_bg = np.load(S0_STATS / f"C_bg_{l}.npy").astype(np.float64)
    mz = np.load(S0_STATS / f"mu_bg_{l}.npz")
    mu_bg = {k: mz[k].astype(np.float64) for k in mz.files}
    return C_neu, C_bg, mu_bg

def load_phi_donor_mu():
    z = np.load(S0_STATS / "donor_mu.npz", allow_pickle=True)
    keys = [(str(r), str(o)) for r, o in z["keys"]]
    out = {}
    for name in z.files:
        if name.startswith("mu_"):
            l = int(name[3:])
            arr = z[name]
            out[l] = {k: arr[i] for i, k in enumerate(keys)}
    return out

def write_qwen(lm, E, don, lays):
    """Exact Stage 0 / Thread 3 'replace' recipe on Qwen3-4B (zero tuning on Qwen)."""
    m_ctx = len(WRITE_CTX)
    S = lm.capture([lm.ids(fill(c, e["name"]), e["name"]) for e in E for c in WRITE_CTX], lays, batch=32)
    d = lm.capture([lm.ids(fill("Fact: {X}", f["subject"]), f["subject"]) for f in don], lays, batch=32)
    rel = np.array([f["relation"] for f in don])
    obj = np.array([f["object"] for f in don])
    n = len(E)
    W = {}
    for l in lays:
        mu = np.stack([d[(l, "out")][(rel == e["relation"]) & (obj == e["object"])].mean(0) for e in E])
        W[f"a{l}"] = S[(l, "a")].reshape(n, m_ctx, -1).mean(1).astype(np.float32)
        W[f"mid{l}"] = S[(l, "mid")].reshape(n, m_ctx, -1).astype(np.float32)
        W[f"v{l}"] = (mu - S[(l, "out")].reshape(n, m_ctx, -1)[:, 0]).astype(np.float32)
    return W

def map_key_phi(lm_phi, W_q, q_l, p_l, corpus, kind, route):
    """Raw Phi key (N x d_ff) built strictly from Qwen states via frozen neutral map."""
    if route == "a":
        M = load_map("a", q_l, p_l, corpus, kind)
        return apply_map(M, W_q[f"a{q_l}"])
    M = load_map("mid", q_l, p_l, corpus, kind)
    x = W_q[f"mid{q_l}"]                               # (N, 6, d_q)
    N, m_ctx, _ = x.shape
    z_np = apply_map(M, x.reshape(-1, x.shape[-1])).reshape(N, m_ctx, -1)
    ly = lm_phi.layers[p_l]
    dt = ly.post_attention_layernorm.weight.dtype
    z_mx = mx.array(z_np.astype(np.float32)).astype(dt)
    a = lm_phi.inner(ly.mlp, ly.post_attention_layernorm(z_mx)).astype(mx.float32).mean(1)
    mx.eval(a)
    return np.array(a, dtype=np.float32)

def cos_mean(A, B):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    ok = (na > 1e-12) & (nb > 1e-12)
    if not ok.any():
        return 0.0
    return float(((A[ok] * B[ok]).sum(1) / (na[ok] * nb[ok])).mean())

def qwen_own_check(lm, E, W, q_ends):
    """Report Qwen's own multi-layer static recall across q_ends (M=4) using simple unwhitened/C_q-free check?
    Uses Qwen's own simple layer-mean delta (no gate, diagnostic only)."""
    J = ask(lm, E)
    it = [lm.ids(p, E[i]["name"]) for i, _, p in J]
    ix = np.array([i for i, _, _ in J])
    tx0 = lm.answer(it, batch=32)[0]
    def sc(tx):
        h = np.array([hit(t, golds(E[i])) for (i, _, _), t in zip(J, tx)], int).reshape(len(E), 4)
        return [round(100.0 * float(h[:, 0].mean()), 1), round(100.0 * float(h[:, 1:].mean()), 1)]
    res = {"unmodified_qwen": sc(tx0)}
    rows = []
    # Quick single-layer L11, L17, L23 key-free? Wait: use diagonal second moment from bg? Even cleaner: skip heavy 9728x9728 C_q in qdev —
    # capture & report Qwen's own residual-norm + cosine stats on dev (and run diagonal-whitened own check for transparency).
    for qe in q_ends:
        lays = q_win(qe, 4)
        ed = {}
        for l in lays:
            K = W[f"a{l}"].astype(np.float64)
            # Self-normalized ridge key (diag C = mean(K^2) + eps) just for quick diagnostic sanity check
            K_n = K / np.maximum((K ** 2).sum(1, keepdims=True), 1e-12)
            D = (1.5 / 4.0) * W[f"v{l}"]
            ed[l] = (D.astype(np.float32), K_n.astype(np.float32), ix[:, None])
        tx = lm.answer(it, edits=ed, batch=32)[0]
        res[f"qwen_diag_M4_end{qe}"] = sc(tx)
        for (i, q, p), t in zip(J, tx):
            rows.append(dict(arm=f"qwen_diag_M4_end{qe}", id=E[i]["id"], name=E[i]["name"], relation=E[i]["relation"],
                             query=q, want=E[i]["object"], got=t, hit=int(hit(t, golds(E[i])))))
        say(f"qwen_diag_M4_end{qe}:", res[f"qwen_diag_M4_end{qe}"])
    return res, rows

# ---------- PHASES ----------
def phase_qdev():
    OUT.mkdir(exist_ok=True); MAPS.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    dev, B, F, don = load_data("dev")
    X = neutral_texts()
    from mlx_lm.utils import load_tokenizer, snapshot_download
    tp = load_tokenizer(Path(snapshot_download(PHI_ID, local_files_only=True, allow_patterns=["*.json", "*.txt", "*.model"])))._tokenizer
    with gpu(max_minutes=14.5):
        lm = LM(QWEN_ID)
        w0 = lm.weight_hash()
        P = word_end_pairs(lm.t, tp, X, maxp=MAXP, seed=1)
        np.save(DATA / "pairs_prose.npy", P)
        bt, bp, bi = bg_name_pairs(lm.t, tp, B)
        np.save(DATA / "pairs_bg.npy", bp)
        np.save(DATA / "pairs_bg_ent.npy", bi)
        json.dump(bt, open(DATA / "bg_texts.json", "w"))
        say(f"pairs: prose={len(P)}, bg={len(bp)} ({len(B)} names)")
        # Capture prose + bg with spaces=('mid','out') for all layers, and 'a' only for A_Q_LAYS in tiny chunks!
        for l_chunk in (Q_ALL[:7], Q_ALL[7:14], Q_ALL[14:]):
            st = lm.states_multi_pos(X, P[:, 0], P[:, 1], l_chunk, spaces=("mid", "out"), batch=24)
            sb = lm.states_multi_pos(bt, bp[:, 0], bp[:, 1], l_chunk, spaces=("mid", "out"), batch=24)
            for l in l_chunk:
                for w in ("mid", "out"):
                    np.save(DATA / f"q_prose_{w}_{l}.npy", st[(l, w)].astype(np.float16))
                    np.save(DATA / f"q_bg_{w}_{l}.npy", sb[(l, w)].astype(np.float16))
            del st, sb
            clear()
            say(f"saved Qwen mid+out chunk {l_chunk} {mem()}")
        # Capture 'a' only for A_Q_LAYS (chunks of 4 layers, MAXP_A=12000 float16)
        for i0 in range(0, len(A_Q_LAYS), 4):
            lc = A_Q_LAYS[i0:i0 + 4]
            st_a = lm.states_multi_pos(X, P[:MAXP_A, 0], P[:MAXP_A, 1], lc, spaces=("a",), batch=24)
            sb_a = lm.states_multi_pos(bt, bp[:, 0], bp[:, 1], lc, spaces=("a",), batch=24)
            for l in lc:
                np.save(DATA / f"q_prose_a_{l}.npy", st_a[(l, "a")].astype(np.float16))
                np.save(DATA / f"q_bg_a_{l}.npy", sb_a[(l, "a")].astype(np.float16))
            del st_a, sb_a
            clear()
            say(f"saved Qwen a chunk {lc} {mem()}")
        # Capture Qwen dev writes across Q_ALL
        W = write_qwen(lm, dev, don, Q_ALL)
        np.savez(DATA / "q_dev.npz", **W)
        # Quick diagnostic check on Qwen dev (zero tuning)
        res_q, rows_q = qwen_own_check(lm, dev, W, Q_ENDS)
        json.dump(res_q, open(OUT / "qwen_dev_diag.json", "w"), indent=1)
        jsonl_write(OUT / "qwen_dev_diag_raw.jsonl", rows_q)
        assert lm.weight_hash() == w0
    say("QDEV DONE")

def phase_phin():
    X = neutral_texts()
    P = np.load(DATA / "pairs_prose.npy")
    bp = np.load(DATA / "pairs_bg.npy")
    bt = json.load(open(DATA / "bg_texts.json"))
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        st = lm.states_multi_pos(X, P[:, 0], P[:, 2], P_ALL, spaces=("mid", "out"), batch=24)
        sb = lm.states_multi_pos(bt, bp[:, 0], bp[:, 2], P_ALL, spaces=("mid", "out"), batch=24)
        for l in P_ALL:
            for w in ("mid", "out"):
                np.save(DATA / f"p_prose_{w}_{l}.npy", st[(l, w)].astype(np.float16))
                np.save(DATA / f"p_bg_{w}_{l}.npy", sb[(l, w)].astype(np.float16))
        del st, sb
        clear()
        st_a = lm.states_multi_pos(X, P[:MAXP_A, 0], P[:MAXP_A, 2], A_P_LAYS, spaces=("a",), batch=24)
        sb_a = lm.states_multi_pos(bt, bp[:, 0], bp[:, 2], A_P_LAYS, spaces=("a",), batch=24)
        for l in A_P_LAYS:
            np.save(DATA / f"p_prose_a_{l}.npy", st_a[(l, "a")].astype(np.float16))
            np.save(DATA / f"p_bg_a_{l}.npy", sb_a[(l, "a")].astype(np.float16))
        del st_a, sb_a
        clear()
        assert lm.weight_hash() == w0
        say(f"saved Phi prose+bg for {P_ALL} {mem()}")
    say("PHIN DONE")

def phase_fit():
    """CPU ONLY (no GPU lock). Fits prose_only & prose_plus_bg x ridge_scaled & rotation for all window pairs."""
    P = np.load(DATA / "pairs_prose.npy")
    bi = np.load(DATA / "pairs_bg_ent.npy")
    # Held-out prose sentences
    s_u = np.unique(P[:, 0])
    s_perm = np.random.default_rng(2).permutation(s_u)
    k_s = int(np.ceil(len(s_u) * HELD_PROSE / len(P)))
    te_prose = np.isin(P[:, 0], s_perm[:k_s])
    # Held-out bg names (24/120 completely unseen bg names)
    bg_perm = np.random.default_rng(42).permutation(np.unique(bi))
    te_bg = np.isin(bi, bg_perm[:HELD_BG_NAMES])
    say(f"fit splits: prose train={(~te_prose).sum()} test={te_prose.sum()} | bg train={(~te_bg).sum()} test={te_bg.sum()}")

    # Collect all unique (space, q_l, p_l) pairs needed
    pairs_needed = set()
    for qe in Q_ENDS:
        for M, p_win in P_WINS.items():
            for ql, pl in zip(q_win(qe, M), p_win):
                pairs_needed.add(("mid", ql, pl))
                pairs_needed.add(("out", ql, pl))
    for qe in A_Q_ENDS:
        for ql, pl in zip(q_win(qe, 4), P_WINS[4]):
            pairs_needed.add(("a", ql, pl))
    pairs_needed = sorted(pairs_needed)
    say(f"total unique (space, q_l, p_l) pairs: {len(pairs_needed)}")

    H_ = {}
    qual = {}
    for sp, ql, pl in pairs_needed:
        xp = np.load(DATA / f"q_prose_{sp}_{ql}.npy").astype(np.float32)
        yp = np.load(DATA / f"p_prose_{sp}_{pl}.npy").astype(np.float32)
        xb = np.load(DATA / f"q_bg_{sp}_{ql}.npy").astype(np.float32)
        yb = np.load(DATA / f"p_bg_{sp}_{pl}.npy").astype(np.float32)
        tp_mask = te_prose[:len(xp)]
        x_tr_p, y_tr_p = xp[~tp_mask], yp[~tp_mask]
        x_te_p, y_te_p = xp[tp_mask], yp[tp_mask]
        x_tr_b, y_tr_b = xb[~te_bg], yb[~te_bg]
        x_te_b, y_te_b = xb[te_bg], yb[te_bg]
        # 50/50 variance weight on bg name tokens vs prose word-ends in prose_plus_bg
        w_bg = float(len(x_tr_p)) / max(float(len(x_tr_b)), 1.0)
        for corpus in CORPORA:
            if corpus == "prose_only":
                X_tr, Y_tr, w_tr = x_tr_p, y_tr_p, None
            else:
                X_tr = np.concatenate([x_tr_p, x_tr_b], axis=0)
                Y_tr = np.concatenate([y_tr_p, y_tr_b], axis=0)
                w_tr = np.concatenate([np.ones(len(x_tr_p)), np.full(len(x_tr_b), w_bg)])
            for kind in KINDS:
                M_fit = fit_map(X_tr, Y_tr, kind, weights=w_tr)
                fn = map_fname(sp, ql, pl, corpus, kind)
                np.savez(MAPS / fn, **M_fit)
                H_[fn] = fsha(MAPS / fn)
                # Held-out prose quality
                ap = apply_map(M_fit, x_te_p) - M_fit["my"]
                bp_t = y_te_p - M_fit["my"]
                p_r2 = float(1.0 - ((ap - bp_t) ** 2).sum() / max((bp_t ** 2).sum(), 1e-12))
                # Held-out bg-name quality (centered on held-out bg mean to measure discriminative name alignment!)
                ab = apply_map(M_fit, x_te_b)
                ab_c = ab - ab.mean(0)
                yb_c = y_te_b - y_te_b.mean(0)
                bg_r2 = float(1.0 - ((ab - y_te_b) ** 2).sum() / max(((y_te_b - M_fit["my"]) ** 2).sum(), 1e-12))
                qual[fn] = dict(
                    prose_cos=round(cos_mean(ap, bp_t), 4),
                    prose_r2=round(p_r2, 4),
                    bg_cos_raw=round(cos_mean(ab, y_te_b), 4),
                    bg_cos_centered=round(cos_mean(ab_c, yb_c), 4),
                    bg_r2=round(bg_r2, 4),
                )
        if sp == "a":
            say(f"fit {sp} q{ql}->p{pl}: prose_bg rot bg_cos_c={qual[map_fname(sp,ql,pl,'prose_plus_bg','rotation')]['bg_cos_centered']} ridge bg_cos_c={qual[map_fname(sp,ql,pl,'prose_plus_bg','ridge_scaled')]['bg_cos_centered']}")
        del xp, yp, xb, yb
    json.dump(qual, open(OUT / "map_quality.json", "w"), indent=1)
    json.dump(H_, open(OUT / "maps_sha256.json", "w"), indent=1)
    say(f"FIT DONE ({len(H_)} maps saved & hashed)")

def _phi_preconds(lays, beta, lam):
    chols = {}
    for l in lays:
        C_neu, C_bg, mu_bg = load_phi_stats(l)
        C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
        del C_bg
        chols[l] = (memit.cholesky_factor(C0), mu_bg)
        del C0, C_neu
    gc.collect()
    return chols

def phase_pdev():
    dev, B, F, don = load_data("dev")
    grps = make_groups(dev, sz=20, seed=5)
    fd = [f for f in F if f["split"] == "dev"]
    rd_base = json.load(open(S0_STATS / "real_dev_base.json"))
    b0_real = np.array(rd_base["hit"], int)
    d_mu_phi = load_phi_donor_mu()
    W_q = np.load(DATA / "q_dev.npz")
    maps_h = json.load(open(OUT / "maps_sha256.json"))
    sw_path = OUT / "pdev_sweep.jsonl"
    # Phase 1: fast single-edit sweep across all (M, q_end, corpus, kind, route) x alpha in {1.5, 2, 4, 6}
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J = ask(lm, dev)
        it_by_e = [[lm.ids(p, dev[i]["name"]) for (_, _, p) in J[4 * i:4 * i + 4]] for i in range(len(dev))]
        it_all = [x for row in it_by_e for x in row]
        ix1 = np.repeat(np.arange(len(dev)), 4)[:, None]
        itr_real = [lm.ids(realq(f), f["subject"]) for f in fd]
        q0_all = [it_by_e[j][0] for j in range(len(dev))]
        tx_base = lm.answer(q0_all, batch=64)[0]
        lp_single = single_leak_pairs(dev, k_per=3, seed=11)
        lk_s_base = {(i, j): int(hit(tx_base[j], golds(dev[i]))) for i, j in lp_single}
        lp_grp = leak_pairs_for_groups(dev, grps, k_per=3, seed=11)
        lk_g_base = {(i, j): int(hit(tx_base[j], golds(dev[i]))) for _, i, j in lp_grp}
        rels = [e["relation"] for e in dev]

        # Phi's own raw keys for cosine comparison (apples-to-apples vs Thread 3's 0.110!)
        w_dev_items = [lm.ids(fill(c, e["name"]), e["name"]) for e in dev for c in WRITE_CTX]
        cap_phi_dev = lm.capture(w_dev_items, P_ALL, batch=64)
        k_phi_own = {l: cap_phi_dev[(l, "a")].reshape(len(dev), len(WRITE_CTX), -1).mean(1).astype(np.float64) for l in P_ALL}
        del cap_phi_dev
        clear()

        # Build candidate (M, q_end, corpus, kind, route) combos
        combos = []
        for M, p_win in P_WINS.items():
            for qe in Q_ENDS:
                for corpus in CORPORA:
                    for kind in KINDS:
                        combos.append((M, qe, corpus, kind, "mid"))
        for qe in A_Q_ENDS:
            for corpus in CORPORA:
                for kind in KINDS:
                    combos.append((4, qe, corpus, kind, "a"))
        say(f"pdev: {len(combos)} (M, q_end, corpus, kind, route) combos")

        # Deduplicate unique (route, ql, pl, corpus, kind) & (ql, pl, corpus, kind) so RAM stays < 1.2 GB!
        beta0, lam0, rho0 = 50.0, 0.01, 0.1
        uniq_k = sorted({(rt, ql, pl, corpus, kind) for M, qe, corpus, kind, rt in combos for ql, pl in zip(q_win(qe, M), P_WINS[M])})
        uniq_v = sorted({(ql, pl, corpus, kind) for M, qe, corpus, kind, _ in combos for ql, pl in zip(q_win(qe, M), P_WINS[M])})
        say(f"deduplicated keys={len(uniq_k)}, vals={len(uniq_v)}")
        raw_V_u = {}
        for ql, pl, corpus, kind in uniq_v:
            raw_V_u[(ql, pl, corpus, kind)] = apply_map(load_map("out", ql, pl, corpus, kind), W_q[f"v{ql}"], linear=True).astype(np.float32)

        # Compute raw mapped keys & whiten per Phi layer (keep ONLY float16 K_ctr & Z? No, 240*72*8192*4=0.56GB -> float16 = 0.28GB!)
        Z_u, Kc_u = {}, {}
        cr_u, cc_u = {}, {}
        for pl in P_ALL:
            sub_k = [uk for uk in uniq_k if uk[2] == pl]
            if not sub_k:
                continue
            clear()
            C_neu, C_bg, mu_bg = load_phi_stats(pl)
            C0 = memit.build_preconditioner(C_neu, C_bg, beta=beta0, lam=lam0, inplace=True)
            del C_bg
            L_chol = memit.cholesky_factor(C0)
            del C0, C_neu
            gc.collect()
            own_c = memit.center_keys(k_phi_own[pl], rels, mu_bg)
            for uk in sub_k:
                rt, ql, _, corpus, kind = uk
                kp = map_key_phi(lm, W_q, ql, pl, corpus, kind, rt)
                cr_u[uk] = cos_mean(kp, k_phi_own[pl])
                kc = memit.center_keys(kp, rels, mu_bg)
                cc_u[uk] = cos_mean(kc, own_c)
                Kc_u[uk] = kc.astype(np.float16)
                Z_u[uk] = memit.solve_with_chol(L_chol, kc).astype(np.float16)
            del L_chol
            gc.collect()
            say(f"whitened {len(sub_k)} unique keys for Phi L{pl} ({mem()})")

        cos_raw = {cb: round(float(np.mean([cr_u[(cb[4], ql, pl, cb[2], cb[3])] for ql, pl in zip(q_win(cb[1], cb[0]), P_WINS[cb[0]])])), 4) for cb in combos}
        cos_ctr = {cb: round(float(np.mean([cc_u[(cb[4], ql, pl, cb[2], cb[3])] for ql, pl in zip(q_win(cb[1], cb[0]), P_WINS[cb[0]])])), 4) for cb in combos}

        # Fast single-edit sweep across alphas={1.5, 2, 4, 6}
        alphas = [1.5, 2.0, 4.0, 6.0]
        rows = []
        for ci, cb in enumerate(combos):
            M, qe, corpus, kind, route = cb
            p_win = P_WINS[M]
            q_w = q_win(qe, M)
            K1 = {}
            V_cb = {}
            for ql, pl in zip(q_w, p_win):
                uk = (route, ql, pl, corpus, kind)
                Z = Z_u[uk].astype(np.float64)
                Kc = Kc_u[uk].astype(np.float64)
                K1[pl] = (Z / ((Z * Kc).sum(1, keepdims=True) * (1.0 + rho0))).astype(np.float32)
                V_cb[pl] = raw_V_u[(ql, pl, corpus, kind)]
            for a in alphas:
                ed = {pl: (((a / M) * V_cb[pl]).astype(np.float32), K1[pl], ix1) for pl in p_win}
                tx, gn, _ = lm.answer(it_all, edits=ed, batch=64)
                h = np.array([hit(t, golds(dev[i])) for (i, _, _), t in zip(J, tx)], int).reshape(len(dev), 4)
                row = dict(stage="single_scan", M=M, p_win=p_win, q_end=qe, q_win=q_w,
                           corpus=corpus, kind=kind, route=route, center=True, beta=beta0, lam=lam0, rho=rho0, alpha=a,
                           cos_raw=cos_raw[cb], cos_ctr=cos_ctr[cb],
                           q0=round(100.0 * float(h[:, 0].mean()), 2),
                           para=round(100.0 * float(h[:, 1:].mean()), 2),
                           gain=round(float(gn.mean()), 4))
                rows.append(row)
            best_cb = max(rows[-len(alphas):], key=lambda r: min(r["q0"] / 40.0, r["para"] / 30.0))
            say(f"[{ci + 1}/{len(combos)}] M={M} qe={qe} {corpus:13s} {kind:12s} {route:3s} cos_r={cos_raw[cb]:.3f} cos_c={cos_ctr[cb]:.3f} -> best a={best_cb['alpha']} q0={best_cb['q0']} para={best_cb['para']}")

        # Take top 10 distinct combos by single-edit min(q0/40, para/30) and run full dev single-leak + stack20 + col!
        best_per_cb = []
        seen_cb = set()
        for r in sorted(rows, key=lambda x: (min(x["q0"] / 40.0, x["para"] / 30.0), x["q0"]), reverse=True):
            cb = (r["M"], r["q_end"], r["corpus"], r["kind"], r["route"])
            if cb not in seen_cb:
                seen_cb.add(cb)
                best_per_cb.append(r)
        top_cands = best_per_cb[:10]
        full_rows = []
        for r in top_cands:
            cb = (r["M"], r["q_end"], r["corpus"], r["kind"], r["route"])
            M, p_win, q_w = r["M"], r["p_win"], r["q_win"]
            a_grid = sorted({round(x, 2) for x in [max(1.0, r["alpha"] / 2), r["alpha"], min(8.0, r["alpha"] * 1.5)]})
            K1 = {}
            V_cb = {}
            for ql, pl in zip(q_w, p_win):
                uk = (r["route"], ql, pl, r["corpus"], r["kind"])
                Z = Z_u[uk].astype(np.float64)
                Kc = Kc_u[uk].astype(np.float64)
                K1[pl] = (Z / ((Z * Kc).sum(1, keepdims=True) * (1.0 + rho0))).astype(np.float32)
                V_cb[pl] = raw_V_u[(ql, pl, r["corpus"], r["kind"])]
            for a in a_grid:
                it_l1 = [it_by_e[j][0] for _, j in lp_single]
                ix_l1 = np.array([i for i, _ in lp_single])[:, None]
                tx_l1 = lm.answer(it_l1, edits={pl: (((a / M) * V_cb[pl]).astype(np.float32), K1[pl], ix_l1) for pl in p_win}, batch=64)[0]
                lk1 = 100.0 * float(np.mean([hit(t, golds(dev[i])) for t, (i, _) in zip(tx_l1, lp_single)]))
                lk1_r = 100.0 * float(np.mean([int(hit(t, golds(dev[i]))) - lk_s_base[(i, j)] for t, (i, j) in zip(tx_l1, lp_single)]))
                ed1 = {pl: (((a / M) * V_cb[pl]).astype(np.float32), K1[pl], ix1) for pl in p_win}
                tx1, gn1, _ = lm.answer(it_all, edits=ed1, batch=64)
                h1 = np.array([hit(t, golds(dev[i])) for (i, _, _), t in zip(J, tx1)], int).reshape(len(dev), 4)
                q20, p20, lkh20, lki20, col20 = [], [], [], [], []
                for gi, g in enumerate(grps):
                    N = len(g)
                    edits = {}
                    for ql, pl in zip(q_w, p_win):
                        uk = (r["route"], ql, pl, r["corpus"], r["kind"])
                        Ke, _ = memit.solve_dual_from_Z(Z_u[uk][g].astype(np.float64), Kc_u[uk][g].astype(np.float64), rho=rho0)
                        edits[pl] = (((a / M) * V_cb[pl][g]).astype(np.float32), Ke)
                    it_g = [it_by_e[i][q] for i in g for q in range(4)]
                    ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
                    tx_g = lm.answer(it_g, edits={pl: (D, K, ix_g) for pl, (D, K) in edits.items()}, batch=64)[0]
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
                    tx_lg = lm.answer(it_lg, edits={pl: (D, K, ix_lg) for pl, (D, K) in edits.items()}, batch=64)[0]
                    for t, (_, i, j) in zip(tx_lg, lps):
                        lkh20.append(int(hit(t, golds(dev[i]))))
                    ix_r = np.repeat(np.arange(N)[None, :], len(itr_real), 0)
                    tx_r = lm.answer(itr_real, edits={pl: (D, K, ix_r) for pl, (D, K) in edits.items()}, batch=64)[0]
                    hr = np.array([hit(t, golds(f), True) for t, f in zip(tx_r, fd)], int)
                    col20.append(100.0 * float((b0_real - hr).mean()))
                fr = dict(
                    stage="full_eval", M=M, p_win=p_win, q_end=r["q_end"], q_win=q_w,
                    corpus=r["corpus"], kind=r["kind"], route=r["route"], center=True, beta=beta0, lam=lam0, rho=rho0, alpha=a,
                    cos_raw=r["cos_raw"], cos_ctr=r["cos_ctr"],
                    s1_q0=round(100.0 * float(h1[:, 0].mean()), 2),
                    s1_para=round(100.0 * float(h1[:, 1:].mean()), 2),
                    s1_leak=round(lk1, 2), s1_leak_rise=round(lk1_r, 2),
                    st20_q0=round(100.0 * float(np.mean(q20)), 2),
                    st20_para=round(100.0 * float(np.mean(p20)), 2),
                    st20_leak_h=round(100.0 * float(np.mean(lkh20)), 2),
                    st20_leak_i=round(100.0 * float(np.mean(lki20)), 2),
                    st20_col=round(float(np.mean(col20)), 2),
                )
                full_rows.append(fr)
                say(f"[FULL] M={M} qe={fr['q_end']} {fr['corpus']:13s} {fr['kind']:12s} {fr['route']:3s} a={a} | s1={fr['s1_q0']}/{fr['s1_para']} lk1={fr['s1_leak']} | st20={fr['st20_q0']}/{fr['st20_para']} lkh={fr['st20_leak_h']} lki={fr['st20_leak_i']} col={fr['st20_col']}")
        del Z_u, Kc_u, raw_V_u
        clear()
        assert lm.weight_hash() == w0

    # Selection rule (prefer high single + stack20 recall with leak < 5% and col < 3 pts)
    def pick(rs):
        p1 = [x for x in rs if x["s1_leak_rise"] < 5.0 and x["st20_leak_h"] < 5.0 and x["st20_leak_i"] < 5.0 and x["st20_col"] < 3.0]
        if p1:
            return max(p1, key=lambda x: (x["st20_q0"] + x["s1_q0"], x["st20_para"] + x["s1_para"], -x["st20_col"]))
        p2 = [x for x in rs if x["st20_col"] < 5.0 and x["s1_leak_rise"] < 10.0]
        if p2:
            return max(p2, key=lambda x: (x["st20_q0"] + x["s1_q0"], x["st20_para"] + x["s1_para"], -x["st20_col"]))
        return max(rs, key=lambda x: (x["s1_q0"] - 3.0 * max(0.0, x["s1_leak_rise"] - 5.0) - 3.0 * max(0.0, x["st20_col"] - 5.0)))

    best = pick(full_rows)
    jsonl_write(sw_path, rows + full_rows)
    json.dump(dict(locked=best, maps_sha256=maps_h, n_single_scan=len(rows), n_full_eval=len(full_rows)),
              open(OUT / "locked.json", "w"), indent=1)
    say("LOCKED STAGE 1:", best)

def phase_qs1():
    b = check_frozen()
    E, B, F, don = load_data("s1")
    assert len(E) == 140
    q_w = b["q_win"]
    with gpu(max_minutes=14.5):
        lm = LM(QWEN_ID)
        w0 = lm.weight_hash()
        W = write_qwen(lm, E, don, q_w)
        np.savez(DATA / "q_s1.npz", **W)
        res_q, rows_q = qwen_own_check(lm, E, W, [b["q_end"]])
        json.dump(res_q, open(OUT / "qwen_s1_diag.json", "w"), indent=1)
        jsonl_write(OUT / "qwen_s1_diag_raw.jsonl", rows_q)
        assert lm.weight_hash() == w0
    say("QS1 DONE")

def rand_like(D, seed):
    r = np.random.default_rng(seed).normal(size=D.shape)
    return (r * np.linalg.norm(D, axis=1, keepdims=True) / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)).astype(np.float32)

def rotation_mat(d, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)).astype(np.float32))
    return (q * np.sign(np.diag(r))).astype(np.float32)

def phase_ps1():
    b = check_frozen()
    hashes = {fn: fsha(H / fn) for fn in ("SPEC.md", "splits.json", "common.py", "engine.py", "memit.py", "stage0.py", "stage1.py")}
    hashes["locked.json"] = fsha(OUT / "locked.json")
    hashes["maps_sha256.json"] = fsha(OUT / "maps_sha256.json")
    (OUT / "code_hashes_stage1.txt").write_text("\n".join(f"{v}  {k}" for k, v in hashes.items()) + "\n")

    M, p_win, q_w = b["M"], b["p_win"], b["q_win"]
    corpus, kind, route = b["corpus"], b["kind"], b["route"]
    beta, lam, rho, alpha = b["beta"], b["lam"], b["rho"], b["alpha"]
    E, B, F, don = load_data("s1")
    ft = [f for f in F if f["split"] == "test"]
    grps20 = make_groups(E, sz=20, seed=5)
    grps5 = make_groups(E, sz=5, seed=5)
    assert len(grps20) == 7
    at = {e["id"]: i for i, e in enumerate(E)}
    wr = np.array([at[e["wrong_id"]] for e in E])
    rels = [e["relation"] for e in E]
    n_E = len(E)
    W_q = np.load(DATA / "q_s1.npz")
    d_mu_phi = load_phi_donor_mu()

    raw_rows, leak_rows, col_rows = [], [], []
    with gpu(max_minutes=14.5):
        lm = LM(PHI_ID)
        w0 = lm.weight_hash()
        J = ask(lm, E)
        it = [lm.ids(p, E[i]["name"]) for i, _, p in J]
        it_by_e = [it[4 * i:4 * i + 4] for i in range(n_E)]
        ix1 = np.repeat(np.arange(n_E), 4)[:, None]
        itr = [lm.ids(realq(f), f["subject"]) for f in ft]
        b_real_tx = lm.answer(itr, batch=64)[0]
        ok_real = np.array([hit(t, golds(f), True) for t, f in zip(b_real_tx, ft)], int)
        say("s1 real_test unedited acc:", round(100.0 * ok_real.mean(), 2))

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

        # Build transferred keys & deltas (ZERO s1 names or donors seen by Phi!)
        K_tr_raw, D_tr, Z_tr, K_tr_ctr = {}, {}, {}, {}
        # Also build Phi's own keys & deltas for ceiling + matched-alpha hybrid ablations + cosine measurement
        w_s1 = [lm.ids(fill(c, e["name"]), e["name"]) for e in E for c in WRITE_CTX]
        f_s1 = [lm.ids(fill("Fact: {X}", e["name"]), e["name"]) for e in E]
        cap_w = lm.capture(w_s1, p_win, batch=64)
        cap_f = lm.capture(f_s1, [p_win[-1]], batch=64)
        h0_phi = cap_f[(p_win[-1], "out")].astype(np.float64)
        z_star_phi = np.stack([d_mu_phi[p_win[-1]][(e["relation"], e["object"])] for e in E]).astype(np.float64)
        D_phi_own = ((alpha / M) * (z_star_phi - h0_phi)).astype(np.float32)

        K_phi_own_raw, K_phi_own_ctr, Z_phi_own = {}, {}, {}
        cos_raw_l, cos_ctr_l, mu_proj_l = {}, {}, {}
        for ql, pl in zip(q_w, p_win):
            kp = map_key_phi(lm, W_q, ql, pl, corpus, kind, route)
            vp = apply_map(load_map("out", ql, pl, corpus, kind), W_q[f"v{ql}"], linear=True)
            K_tr_raw[pl] = kp
            D_tr[pl] = ((alpha / M) * vp).astype(np.float32)
            ko = cap_w[(pl, "a")].reshape(n_E, len(WRITE_CTX), -1).mean(1).astype(np.float32)
            K_phi_own_raw[pl] = ko
            cos_raw_l[str(pl)] = round(cos_mean(kp, ko), 4)
            clear()
            C_neu, C_bg, mu_bg = load_phi_stats(pl)
            C0 = memit.build_preconditioner(C_neu, C_bg if beta > 0 else None, beta=beta, lam=lam, inplace=True)
            del C_bg
            L_chol = memit.cholesky_factor(C0)
            del C0, C_neu
            gc.collect()
            kc = memit.center_keys(kp, rels, mu_bg)
            ko_c = memit.center_keys(ko, rels, mu_bg)
            K_tr_ctr[pl] = kc.astype(np.float32)
            K_phi_own_ctr[pl] = ko_c.astype(np.float32)
            Z_tr[pl] = memit.solve_with_chol(L_chol, kc).astype(np.float32)
            Z_phi_own[pl] = memit.solve_with_chol(L_chol, ko_c).astype(np.float32)
            cos_ctr_l[str(pl)] = round(cos_mean(kc, ko_c), 4)
            del L_chol
            gc.collect()
        del cap_w, cap_f
        clear()
        say(f"key cosine raw={cos_raw_l} mean={np.mean(list(cos_raw_l.values())):.4f} | ctr={cos_ctr_l} mean={np.mean(list(cos_ctr_l.values())):.4f}")

        # Single-edit whitened keys (transferred & phi_own)
        K1_tr = {pl: (Z_tr[pl].astype(np.float64) / ((Z_tr[pl].astype(np.float64) * K_tr_ctr[pl].astype(np.float64)).sum(1, keepdims=True) * (1.0 + rho))).astype(np.float32) for pl in p_win}
        K1_own = {pl: (Z_phi_own[pl].astype(np.float64) / ((Z_phi_own[pl].astype(np.float64) * K_phi_own_ctr[pl].astype(np.float64)).sum(1, keepdims=True) * (1.0 + rho))).astype(np.float32) for pl in p_win}

        # 1. Floor & English explanation
        tx_un, gn_un, _ = lm.answer(it, batch=64)
        log_rec("unmodified", list(range(n_E)), tx_un, gn_un)
        un_q0 = {i: tx_un[4 * i] for i in range(n_E)}
        told_it = [lm.ids(fill(T[E[i]["relation"]]["told"], E[i]["name"], E[i]["object"]) + "\n" + p, E[i]["name"]) for i, _, p in J]
        tx_en, gn_en, _ = lm.answer(told_it, batch=64)
        log_rec("english_explanation", list(range(n_E)), tx_en, gn_en)

        # 2. Single-edit arms (primary transferred + controls + MATCHED-ALPHA hybrids + phi_own ceiling!)
        rot_d = rotation_mat(lm.d, 21)
        rot_k = rotation_mat(lm.dff, 22)
        single_arms = dict(
            transferred={pl: (D_tr[pl], K1_tr[pl], ix1) for pl in p_win},
            random_rotated={pl: (D_tr[pl] @ rot_d, K1_tr[pl] @ rot_k, ix1) for pl in p_win},
            random_value_true_key={pl: (rand_like(D_tr[pl], 7 + pl), K1_tr[pl], ix1) for pl in p_win},
            wrong_entity={pl: (D_tr[pl], K1_tr[pl], wr[ix1]) for pl in p_win},
            true_key_wrong_value={pl: (D_tr[pl][wr], K1_tr[pl], ix1) for pl in p_win},
            qwen_key_phi_value={pl: (D_phi_own, K1_tr[pl], ix1) for pl in p_win},          # matched alpha!
            phi_key_qwen_value={pl: (D_tr[pl], K1_own[pl], ix1) for pl in p_win},          # matched alpha!
            phi_own={pl: (D_phi_own, K1_own[pl], ix1) for pl in p_win},
        )
        for arm, ed in single_arms.items():
            tx, gn, _ = lm.answer(it, edits=ed, batch=64)
            log_rec(arm, list(range(n_E)), tx, gn)
            h = np.array([hit(t, golds(E[i])) for (i, _, _), t in zip(J, tx)], int).reshape(n_E, 4)
            say(f"{arm:24s} -> q0={100*h[:,0].mean():5.1f} para={100*h[:,1:].mean():5.1f}")

        # Single-edit real float32 weight check (first 20 entities = 80 prompts, exact dense ΔW per entity)
        mm_single = 0
        for i in range(20):
            dW_i = {pl: memit.dense_delta_W(D_tr[pl][i:i+1], K1_tr[pl][i:i+1]) for pl in p_win}
            tx_di = lm.answer_dense_multi(it_by_e[i], dW_i, batch=64)
            log_rec("transferred_real_weights", [i], tx_di, np.zeros(4))
            ref_i = [x["got"] for x in raw_rows if x["arm"] == "transferred" and x["id"] == E[i]["id"]]
            mm_single += sum(hit(x, golds(E[i])) != hit(y, golds(E[i])) for x, y in zip(ref_i, tx_di))
        say(f"single real_weights mismatches (20 ents / 80 prompts): {mm_single}/80")

        # Single-edit leak (420 pairs)
        lp1 = single_leak_pairs(E, k_per=3, seed=11)
        it_l1 = [it_by_e[j][0] for _, j in lp1]
        ix_l1 = np.array([i for i, _ in lp1])[:, None]
        tx_l1, gn_l1, _ = lm.answer(it_l1, edits={pl: (D_tr[pl], K1_tr[pl], ix_l1) for pl in p_win}, batch=64)
        for t, g_val, (i, j) in zip(tx_l1, gn_l1, lp1):
            leak_rows.append(dict(arm="transferred", kind="single", group=None, id=E[i]["id"], asked=E[j]["id"],
                                  relation=E[i]["relation"], cluster=E[i]["cluster"], prompt=J[4 * j][2],
                                  golds=golds(E[i]), got=t, got_unedited=un_q0[j], gain=round(float(g_val), 4),
                                  hit=int(hit(t, golds(E[i]))), hit_unedited=int(hit(un_q0[j], golds(E[i])))))

        # Single-edit collateral (all 140 edits x 100 real_test facts = 14,000 graded pairs)
        # Process in 4 chunks of 35 edits to stay crisp in RAM
        nf = len(ft)
        for st_i in range(0, n_E, 35):
            es = list(range(st_i, min(n_E, st_i + 35)))
            ix_c = np.repeat(np.array(es), nf)[:, None]
            tx_c, _, gm_c = lm.answer(itr * len(es), edits={pl: (D_tr[pl], K1_tr[pl], ix_c) for pl in p_win}, batch=64)
            for k, (t, gm) in enumerate(zip(tx_c, gm_c)):
                ei = es[k // nf]
                f = ft[k % nf]
                col_rows.append(dict(arm="transferred", edit_id=E[ei]["id"], real_id=f["id"], relation=f["relation"], object=f["object"],
                                     prompt=realq(f), golds=golds(f), got_unedited=b_real_tx[k % nf], got_edited=t,
                                     max_gain=round(float(gm), 4), hit_unedited=int(ok_real[k % nf]), hit_edited=int(hit(t, golds(f), True))))
        say("single collateral done")

        # 3. Stacking: transferred_stack20 (+ dense fp32 + leak + col), transferred_single_sum, transferred_stack5, phi_own_stack20
        lp20 = leak_pairs_for_groups(E, grps20, k_per=3, seed=11)
        mism_st20 = []
        for gi, g in enumerate(grps20):
            N = len(g)
            Es = [E[i] for i in g]
            ed_tr = {}
            ed_own = {}
            for pl in p_win:
                Ke, _ = memit.solve_dual_from_Z(Z_tr[pl][g], K_tr_ctr[pl][g], rho=rho)
                Ko, _ = memit.solve_dual_from_Z(Z_phi_own[pl][g], K_phi_own_ctr[pl][g], rho=rho)
                ed_tr[pl] = (D_tr[pl][g], Ke)
                ed_own[pl] = (D_phi_own[g], Ko)
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_g, gn_g, _ = lm.answer(it_g, edits={pl: (D, K, ix_g) for pl, (D, K) in ed_tr.items()}, batch=64)
            log_rec("transferred_stack20", g, tx_g, gn_g, grp_id=gi)
            # real weights verification on ALL 7 stack20 groups!
            dW_g = {pl: memit.dense_delta_W(D, K) for pl, (D, K) in ed_tr.items()}
            tx_d = lm.answer_dense_multi(it_g, dW_g, batch=64)
            log_rec("transferred_stack20_real_weights", g, tx_d, np.zeros(len(it_g)), grp_id=gi)
            mism_st20.append(int(sum(hit(x, golds(Es[k // 4])) != hit(y, golds(Es[k // 4])) for k, (x, y) in enumerate(zip(tx_g, tx_d)))))
            # stack20 held-out leak
            lps = [x for x in lp20 if x[0] == gi]
            it_l = [it_by_e[j][0] for _, _, j in lps]
            ix_l = np.repeat(np.arange(N)[None, :], len(it_l), 0)
            tx_l, gn_l, _ = lm.answer(it_l, edits={pl: (D, K, ix_l) for pl, (D, K) in ed_tr.items()}, batch=64)
            for t, g_val, (_, i, j) in zip(tx_l, gn_l, lps):
                leak_rows.append(dict(arm="transferred_stack20", kind="heldout", group=gi, id=E[i]["id"], asked=E[j]["id"],
                                      relation=E[i]["relation"], cluster=E[i]["cluster"], prompt=J[4 * j][2],
                                      golds=golds(E[i]), got=t, got_unedited=un_q0[j], gain=round(float(g_val), 4),
                                      hit=int(hit(t, golds(E[i]))), hit_unedited=int(hit(un_q0[j], golds(E[i])))))
            # stack20 collateral
            ix_r = np.repeat(np.arange(N)[None, :], nf, 0)
            tx_r, _, gm_r = lm.answer(itr, edits={pl: (D, K, ix_r) for pl, (D, K) in ed_tr.items()}, batch=64)
            log_col("transferred_stack20", f"tr_st20-g{gi}", tx_r, gm_r)
            # single_sum control (no joint Gram solve)
            ix_s = np.tile(np.array(g)[None, :], (len(it_g), 1))
            tx_s, gn_s, _ = lm.answer(it_g, edits={pl: (D_tr[pl], K1_tr[pl], ix_s) for pl in p_win}, batch=64)
            log_rec("transferred_single_sum", g, tx_s, gn_s, grp_id=gi)
            ix_sr = np.tile(np.array(g)[None, :], (nf, 1))
            tx_sr, _, gm_sr = lm.answer(itr, edits={pl: (D_tr[pl], K1_tr[pl], ix_sr) for pl in p_win}, batch=64)
            log_col("transferred_single_sum", f"tr_sum-g{gi}", tx_sr, gm_sr)
            # phi_own_stack20 ceiling on exact same s1 groups
            tx_o, gn_o, _ = lm.answer(it_g, edits={pl: (D, K, ix_g) for pl, (D, K) in ed_own.items()}, batch=64)
            log_rec("phi_own_stack20", g, tx_o, gn_o, grp_id=gi)
            tx_or, _, gm_or = lm.answer(itr, edits={pl: (D, K, ix_r) for pl, (D, K) in ed_own.items()}, batch=64)
            log_col("phi_own_stack20", f"phi_own_st20-g{gi}", tx_or, gm_or)
        say("stack20 arms done; real_weight mismatches:", mism_st20)

        for gi, g in enumerate(grps5):
            N = len(g)
            ed_tr = {}
            for pl in p_win:
                Ke, _ = memit.solve_dual_from_Z(Z_tr[pl][g], K_tr_ctr[pl][g], rho=rho)
                ed_tr[pl] = (D_tr[pl][g], Ke)
            it_g = [it_by_e[i][q] for i in g for q in range(4)]
            ix_g = np.repeat(np.arange(N)[None, :], len(it_g), 0)
            tx_g, gn_g, _ = lm.answer(it_g, edits={pl: (D, K, ix_g) for pl, (D, K) in ed_tr.items()}, batch=64)
            log_rec("transferred_stack5", g, tx_g, gn_g, grp_id=gi)
            ix_r = np.repeat(np.arange(N)[None, :], nf, 0)
            tx_r, _, gm_r = lm.answer(itr, edits={pl: (D, K, ix_r) for pl, (D, K) in ed_tr.items()}, batch=64)
            log_col("transferred_stack5", f"tr_st5-g{gi}", tx_r, gm_r)
        say("stack5 done")
        assert lm.weight_hash() == w0

    jsonl_write(OUT / "raw.jsonl", raw_rows)
    jsonl_write(OUT / "leak.jsonl", leak_rows)
    jsonl_write(OUT / "collateral.jsonl", col_rows)
    json.dump(dict(cos_raw_by_layer=cos_raw_l, cos_raw_mean=round(float(np.mean(list(cos_raw_l.values()))), 4),
                   cos_ctr_by_layer=cos_ctr_l, cos_ctr_mean=round(float(np.mean(list(cos_ctr_l.values()))), 4)),
              open(OUT / "key_alignment.json", "w"), indent=1)

    # Compute audited Stage 1 verdict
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

    def leak_stats(arm):
        ls = [x for x in leak_rows if x["arm"] == arm]
        if not ls:
            return None
        return dict(
            edited=round(100.0 * float(np.mean([x["hit"] for x in ls])), 2),
            unedited=round(100.0 * float(np.mean([x["hit_unedited"] for x in ls])), 2),
            rise=boot([x["hit"] - x["hit_unedited"] for x in ls], [x["cluster"] for x in ls]),
            n_pairs=len(ls),
        )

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
        if not cs:
            return None
        by_e = collections.defaultdict(list)
        for x in cs:
            by_e[x["edit_id"]].append(x["hit_unedited"] - x["hit_edited"])
        dr = np.array([100.0 * np.mean(v) for v in by_e.values()])
        gtf = 100.0 * float(np.mean([(x["hit_unedited"] == 1 and x["hit_edited"] == 0) for x in cs]))
        gft = 100.0 * float(np.mean([(x["hit_unedited"] == 0 and x["hit_edited"] == 1) for x in cs]))
        return dict(mean=round(float(dr.mean()), 2), p95=round(float(np.percentile(dr, 95)), 2),
                    worst=round(float(dr.max()), 2), gross_T_to_F=round(gtf, 2), gross_F_to_T=round(gft, 2), n_rows=len(cs))

    def margin_vs_ctrls(arm, is_q0):
        cands = (arm,) + CONTROLS
        by = {}
        for a in cands:
            rs = [x for x in raw_rows if x["arm"] == a and (x["query"] == "q0") == is_q0]
            rs.sort(key=lambda x: (x["id"], x["query"]))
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
    mq0 = margin_vs_ctrls("transferred", True)
    mp = margin_vs_ctrls("transferred", False)
    lk1 = leak_stats("transferred")
    lk20 = leak_stats("transferred_stack20")
    lki20 = instack_leak("transferred_stack20")
    col1 = col_stats("transferred")
    col20 = col_stats("transferred_stack20")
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
    tr1_q0 = arms_out["transferred"]["q0"][0]
    tr20_q0 = arms_out["transferred_stack20"]["q0"][0]
    stacks = bool(transfer and tr20_q0 >= 50.0 and tr20_q0 >= 0.8 * tr1_q0 and lk20["edited"] < 5.0 and lki20["ent_edited"] < 5.0 and col20["mean"] < 5.0)
    per_rel = {a: {rel: round(100.0 * float(np.mean([x["hit"] for x in raw_rows if x["arm"] == a and x["query"] == "q0" and x["relation"] == rel])), 1) for rel in sorted(T)}
               for a in ("transferred", "transferred_stack20", "phi_own", "phi_own_stack20", "english_explanation")}
    verdict = dict(
        TRANSFER=transfer,
        NAME_SPECIFIC=bool(lk1["rise"][0] < 5.0),
        NAME_SPECIFIC_STRICT_LT3=bool(lk1["edited"] < 3.0),
        STACKS=stacks,
        transfer_conditions=transfer_conds,
        locked=b,
        key_alignment=dict(raw_mean=round(float(np.mean(list(cos_raw_l.values()))), 4),
                           ctr_mean=round(float(np.mean(list(cos_ctr_l.values()))), 4),
                           raw_by_layer=cos_raw_l, ctr_by_layer=cos_ctr_l),
        margin_q0=mq0, margin_para=mp,
        arms=arms_out,
        leak_single=lk1, leak_stack20_heldout=lk20, leak_stack20_instack=lki20,
        collateral={a: col_stats(a) for a in sorted({x["arm"] for x in col_rows})},
        follows_other_value_swap=follows_swap,
        follows_other_value_swap_q0=follows_swap_q0,
        real_weight_single_mismatches_of_80=mm_single,
        real_weight_stack20_mismatches=mism_st20,
        per_relation_q0=per_rel,
        unedited_real_acc=round(100.0 * float(ok_real.mean()), 2),
        phi_weights_unchanged=True,
    )
    json.dump(verdict, open(OUT / "verdict.json", "w"), indent=1)
    say("STAGE 1 VERDICT:", json.dumps(verdict, indent=1))

if __name__ == "__main__":
    ph = sys.argv[1]
    dict(qdev=phase_qdev, phin=phase_phin, fit=phase_fit, pdev=phase_pdev, qs1=phase_qs1, ps1=phase_ps1)[ph]()
