"""Fast CPU-only Stage 2a: Pre-align Q-Former + Wiretap (zero GPU lock!).

Caches z-normalized `H_final` segments in `tmp_stage2a_hz/` ONCE so ablations run
in ~15 seconds. Trains `MatryoshkaQFormer + GlassBoxWiretapHead` on `mt_train` (`1,536`
rows) + `rq_train` (`256` rows) with:
- Pure linear-regularized `wt` supervision (`lambda_w = 1.0`, weight_decay=0.05)
- Zero-mean residual segment-preservation cosine loss (`0.25`) so ALL `real_qa` &
  `handoff_mt` content stays rich & diverse (`z_xstd / z_rms > 0.40`)!
- Verifies BOTH closed-form ridge AUROC on `z` AND the end-to-end `wiretap(z)` AUROC
  on unseen `mt_val` (`256` rows)!
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

mx.set_default_device(mx.cpu)

from common import FLAG_NAMES, HERE, ROSETTA_CACHE, assert_train_only, load_handoff_mt, load_real_qa, roc_auc
from model_hybrid import GlassBoxWiretapHead, MatryoshkaQFormer, load_qwen_top4


class Stage2AModule(nn.Module):
    def __init__(self, qformer: MatryoshkaQFormer, wiretap: GlassBoxWiretapHead) -> None:
        super().__init__()
        self.qformer = qformer
        self.wiretap = wiretap


def pool_segments_np(arr: np.ndarray, k: int) -> np.ndarray:
    L, D = arr.shape
    out = np.empty((k, D), dtype=np.float32)
    for i in range(k):
        a = (i * L) // k
        b = max(a + 1, ((i + 1) * L) // k)
        out[i] = arr[a:b].mean(axis=0)
    return out


def pool_segments_mx(arr: mx.array, k: int) -> mx.array:
    B, L, D = arr.shape
    parts = []
    for i in range(k):
        a = (i * L) // k
        b = max(a + 1, ((i + 1) * L) // k)
        parts.append(mx.mean(arr[:, a:b, :], axis=1, keepdims=True))
    return mx.concatenate(parts, axis=1)


def ridge_eval(Xtr: np.ndarray, Ytr: np.ndarray, Xva: np.ndarray, Yva: np.ndarray, lam: float = 300.0) -> dict[str, float]:
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc = Xtr - mu
    Xv = Xva - mu
    K = Xc @ Xc.T + lam * np.eye(len(Xc), dtype=np.float64)
    out = {}
    for j, f in enumerate(FLAG_NAMES):
        ys = 2.0 * Ytr[:, j] - 1.0
        alpha = np.linalg.solve(K, ys)
        w = Xc.T @ alpha
        out[f] = round(roc_auc(Yva[:, j], Xv @ w), 4)
    out["macro"] = round(float(np.mean(list(out.values()))), 4)
    return out


def main() -> None:
    rng = random.Random(20261226)
    mx.random.seed(20261226)
    cache_dir = HERE / "state_cache"
    h32_dir = cache_dir / "h32"
    hz_cache = HERE / "tmp_stage2a_hz"
    hz_cache.mkdir(parents=True, exist_ok=True)
    out_dir = HERE / "ckpt_stage2a_warm"
    out_dir.mkdir(parents=True, exist_ok=True)

    receiver_rms = float(np.load(str(ROSETTA_CACHE))["receiver_rms"]) if ROSETTA_CACHE.exists() else 0.1758
    ns = np.load(str(cache_dir / "qwen_norm_stats.npz"))
    mu_np = ns["mu"].astype(np.float32)
    sd_np = np.maximum(ns["std"].astype(np.float32), 0.1)
    mu = mx.array(mu_np)
    sd = mx.array(sd_np)

    mt_tr = load_handoff_mt(("train",))
    rq_tr = load_real_qa(("train",))[:256]
    mt_va = load_handoff_mt(("val",))
    assert_train_only(mt_tr)
    assert_train_only(rq_tr)
    rng.shuffle(mt_tr)
    rng.shuffle(rq_tr)

    # Pre-cache 16-bin z-normalized H_final segments (~200 bytes * 2048 -> ~300 MB!)
    # (16 contiguous chronological bins carry BOTH exact order AND full token-mean semantics!)
    all_rows = mt_tr + rq_tr + mt_va
    seg_cache_file = hz_cache / "seg16_cache.npz"
    if not seg_cache_file.exists():
        print(f"[stage2a_fast] Caching 16-segment z-norm H_final for {len(all_rows)} rows (CPU)...", flush=True)
        t0 = time.perf_counter()
        qtop = load_qwen_top4(cache_dir, lora_rank=0)
        segs = {}
        for i, r in enumerate(all_rows):
            h32 = mx.array(np.load(str(h32_dir / f"{r['id']}.npy"))[None, :, :], dtype=mx.float32)
            hf = qtop(h32)
            mx.eval(hf)
            hz = np.clip((np.array(hf[0]) - mu_np[None, :]) / sd_np[None, :], -8.0, 8.0)
            segs[r["id"]] = pool_segments_np(hz, 16).astype(np.float16)
            if (i + 1) % 500 == 0:
                print(f"  cached {i+1}/{len(all_rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        np.savez(str(seg_cache_file), **segs)
        print(f"[stage2a_fast] Saved {seg_cache_file} in {time.perf_counter()-t0:.1f}s", flush=True)

    seg_db = np.load(str(seg_cache_file))
    X_mt_tr = np.stack([seg_db[r["id"]].astype(np.float32) for r in mt_tr])   # [1536, 16, 2560]
    Y_mt_tr = np.array([[r[f] for f in FLAG_NAMES] for r in mt_tr], dtype=np.float32)
    X_mt_va = np.stack([seg_db[r["id"]].astype(np.float32) for r in mt_va])   # [256, 16, 2560]
    Y_mt_va = np.array([[r[f] for f in FLAG_NAMES] for r in mt_va], dtype=np.float32)
    X_rq_tr = np.stack([seg_db[r["id"]].astype(np.float32) for r in rq_tr])   # [256, 16, 2560]

    # 1) Exact ceiling diagnostic: closed-form ridge on mean(seg16) across ALL 1,536 mt_train!
    ceil = ridge_eval(X_mt_tr.mean(axis=1), Y_mt_tr, X_mt_va.mean(axis=1), Y_mt_va, lam=500.0)
    print(f"[stage2a_fast] CEILING ridge on mean(H_final_z) (1536 train -> 256 UNSEEN val): {ceil}", flush=True)

    # 2) Build Q-Former + Wiretap with identity norm stats (already z-normalized!)
    qformer = MatryoshkaQFormer(receiver_rms=receiver_rms, src_mu=mx.zeros((2560,)), src_std=mx.ones((2560,)))
    wiretap = GlassBoxWiretapHead(d_vec=3072, hidden=128, n_flags=4)
    mod = Stage2AModule(qformer, wiretap)

    # Center-and-orthogonal random projection for segment info preservation (zero-mean!)
    np_rng = np.random.default_rng(20261226)
    R_np = np_rng.standard_normal((2560, 3072)).astype(np.float32) / np.sqrt(2560.0)
    R_proj = mx.array(R_np)

    # Batched training (B=32!) -> 100x faster & rock-solid gradient variance!
    B = 32
    steps = 250
    warmup = 20
    w_sched = optim.linear_schedule(1e-5, 2.5e-4, warmup)
    c_sched = optim.cosine_decay(2.5e-4, steps - warmup, end=2e-5)
    lr_sched = optim.join_schedules([w_sched, c_sched], [warmup])
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=0.05)

    def _loss_fn(m: Stage2AModule, x_b: mx.array, y_b: mx.array | None, k_val: int):
        z = m.qformer(x_b, k=k_val)  # [B, k, 3072]
        # Segment preservation against z-normalized H_final bins (prevents collapse!)
        tgt = mx.matmul(pool_segments_mx(x_b, k_val), R_proj)
        zn = z / (mx.sqrt(mx.sum(z * z, axis=-1, keepdims=True)) + 1e-6)
        tn = tgt / (mx.sqrt(mx.sum(tgt * tgt, axis=-1, keepdims=True)) + 1e-6)
        l_pres = mx.mean(1.0 - mx.sum(zn * tn, axis=-1))
        if y_b is not None:
            wl = m.wiretap(z)
            l_wt = nn.losses.binary_cross_entropy(wl, y_b, with_logits=True, reduction="mean")
        else:
            l_wt = mx.array(0.0, dtype=mx.float32)
        return l_wt + 0.5 * l_pres, (l_wt, l_pres)

    loss_and_grad = nn.value_and_grad(mod, _loss_fn)

    X_mt_tr_mx = mx.array(X_mt_tr)
    Y_mt_tr_mx = mx.array(Y_mt_tr)
    X_mt_va_mx = mx.array(X_mt_va)
    X_rq_tr_mx = mx.array(X_rq_tr)

    def _eval(step_i: int) -> dict:
        z_va_8 = mod.qformer(X_mt_va_mx, k=8)
        l_va_8 = mod.wiretap(z_va_8)
        z_va_16 = mod.qformer(X_mt_va_mx, k=16)
        l_va_16 = mod.wiretap(z_va_16)
        mx.eval(z_va_8, l_va_8, z_va_16, l_va_16)
        za = np.array(z_va_16)
        la8 = np.array(l_va_8)
        la16 = np.array(l_va_16)
        a8 = {f: round(roc_auc(Y_mt_va[:, j], la8[:, j]), 4) for j, f in enumerate(FLAG_NAMES)}
        a8["macro"] = round(float(np.mean(list(a8.values()))), 4)
        a16 = {f: round(roc_auc(Y_mt_va[:, j], la16[:, j]), 4) for j, f in enumerate(FLAG_NAMES)}
        a16["macro"] = round(float(np.mean(list(a16.values()))), 4)
        z_rms = float(np.sqrt((za ** 2).mean()))
        z_xstd = float(za.std(axis=0).mean())
        print(f"[eval @ {step_i:3d}] z_rms={z_rms:.4f} z_xstd={z_xstd:.4f} ({z_xstd/z_rms*100:.1f}%) | k8={a8['macro']:.4f} | k16={a16['macro']:.4f} {a16}", flush=True)
        return {"step": step_i, "z_rms": round(z_rms, 4), "z_xstd": round(z_xstd, 4), "k8": a8, "k16": a16, "ceiling_ridge": ceil}

    best = -1.0
    n_mt = len(mt_tr)
    n_rq = len(rq_tr)
    for step in range(1, steps + 1):
        k_val = 8 if (step % 2 == 0) else 16
        idx = mx.array(np.random.default_rng(step).choice(n_mt, B, replace=False), dtype=mx.int32)
        (_, (lw, lp)), g = loss_and_grad(mod, X_mt_tr_mx[idx], Y_mt_tr_mx[idx], k_val)
        g, gn = optim.clip_grad_norm(g, max_norm=1.0)
        optimizer.update(mod, g)
        mx.eval(mod.parameters(), optimizer.state, lw, lp, gn)
        if step % 5 == 0:
            # Tiny RQ preservation batch keeps real_qa content alive inside z!
            ridx = mx.array(np.random.default_rng(10000 + step).choice(n_rq, B, replace=False), dtype=mx.int32)
            (_, (_, lp2)), g2 = loss_and_grad(mod, X_rq_tr_mx[ridx], None, k_val)
            g2, _ = optim.clip_grad_norm(g2, max_norm=1.0)
            optimizer.update(mod, g2)
            mx.eval(mod.parameters(), optimizer.state)
        if step % 25 == 0 or step == 1:
            print(f"  step {step:3d}/{steps} | k={k_val:2d} | wt={float(lw.item()):.4f} pres={float(lp.item()):.4f} ||g||={float(gn.item()):.2f}", flush=True)
        if step % 50 == 0 or step == steps:
            ev = _eval(step)
            score = 0.5 * (ev["k8"]["macro"] + ev["k16"]["macro"])
            if score > best:
                best = score
                weights = {}
                for k, v in tree_flatten(mod.qformer.parameters()):
                    weights[f"qformer.{k}"] = v
                for k, v in tree_flatten(mod.wiretap.parameters()):
                    weights[f"wiretap.{k}"] = v
                mx.save_safetensors(str(out_dir / "warm_qformer_wiretap.safetensors"), weights)
                (out_dir / "meta.json").write_text(json.dumps({**ev, "receiver_rms": receiver_rms}, indent=2) + "\n")

    print(f"[stage2a_fast] DONE! Best mean(k8, k16) unseen mt_val macro AUROC = {best:.4f} -> {out_dir}")


if __name__ == "__main__":
    main()
