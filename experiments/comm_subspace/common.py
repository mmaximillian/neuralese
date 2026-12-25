"""Shared utilities for Thread 2 (experiments/comm_subspace/).

Enforces:
  - Offline local-cache model loading (HF_HUB_OFFLINE=1)
  - Atomic shared GPU lock experiments/concept_gap/.gpu.lock with retry loop & finally rmdir
  - Pure-numpy float64 linear map fitting (exact same LAM_GRID for full-rank Ridge and RRR!)
  - Exact ridge-RRR objective B^T (G + lbar I) B = B^T C (A2)
  - Pure-Python Levenshtein / CER
  - Subject/item-clustered bootstrap CIs (supporting 95% and 97.5% Bonferroni CIs)
  - Single-scalar temperature fitting on validation ONLY
"""
import contextlib
import datetime
import difflib
import gc
import hashlib
import os
import re
import resource
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def avail_mem_gb():
    """Return macOS available system memory in GB ((free + inactive + speculative) * page_size)."""
    if sys.platform != "darwin":
        try:
            for line in open("/proc/meminfo"):
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / (1024.0 ** 2), 2)
        except OSError:
            pass
        return 999.0
    out = subprocess.check_output(["vm_stat"], text=True)
    m_ps = re.search(r"page size of (\d+) bytes", out)
    ps = int(m_ps.group(1)) if m_ps else 16384
    pages = {}
    for line in out.splitlines():
        m = re.match(r"Pages (free|inactive|speculative):\s+(\d+)\.", line.strip())
        if m:
            pages[m.group(1)] = int(m.group(2))
    total_pages = pages.get("free", 0) + pages.get("inactive", 0) + pages.get("speculative", 0)
    return round(total_pages * ps / (1024.0 ** 3), 2)


def check_avail_mem(min_gb=40.0):
    avail = avail_mem_gb()
    if avail < min_gb:
        raise MemoryError(f"Available system memory {avail:.2f} GB < required {min_gb:.1f} GB (Round 6 cap)")
    return avail


def apply_mlx_caps(cache_gb=2.0, mem_gb=16.0):
    """Apply MLX cache and memory limits BEFORE any model load (Round 6)."""
    import mlx.core as mx
    mx.set_cache_limit(int(cache_gb * (1024 ** 3)))
    mx.set_memory_limit(int(mem_gb * (1024 ** 3)))
    print(f"[mem_caps] mx.set_cache_limit={cache_gb:.1f}GB mx.set_memory_limit={mem_gb:.1f}GB avail={avail_mem_gb():.1f}GB", flush=True)


def mlx_mem_str():
    import mlx.core as mx
    a, c, p = (x / (1024.0 ** 3) for x in (mx.get_active_memory(), mx.get_cache_memory(), mx.get_peak_memory()))
    return f"mlx(active={a:.2f}/cache={c:.2f}/peak={p:.2f}GB)"


def parse_stop_by(hhmm):
    """Parse HH:MM local time. If already passed within 12h, return a past datetime so job stops immediately."""
    if not hhmm:
        return None
    hh, mm = (int(x) for x in hhmm.strip().split(":"))
    now = datetime.datetime.now()
    dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    # If dt is more than 12h in the past (e.g. set at 22:30 for 01:30? Wait: no, 01:30 would be ~21h ago -> next day)
    if (now - dt).total_seconds() > 12 * 3600:
        dt += datetime.timedelta(days=1)
    return dt


def should_stop(stop_dt):
    return stop_dt is not None and datetime.datetime.now() >= stop_dt


def peak_rss_gb():
    """Return peak process RSS in GB (macOS ru_maxrss is bytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss) / (1024.0 ** 3), 3) if sys.platform == "darwin" else round(float(rss) / (1024.0 ** 2), 3)


def mlx_peak_gb():
    """Return peak MLX Metal GPU memory in GB (D4)."""
    import mlx.core as mx
    return round(float(mx.get_peak_memory()) / (1024.0 ** 3), 3)

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
GPU_LOCK = EXP / "concept_gap/.gpu.lock"

DONOR_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
RECIPIENT_MODEL = "microsoft/Phi-4-mini-instruct"

# Pre-registered EXACT config grids (identical LAM_GRID for full-rank and RRR, A1)
LAM_GRID = [0.01, 0.1, 1.0, 3.0, 10.0]
RANK_GRID = [16, 32, 64, 128, 256, 512]
GAMMA_GRID = [0.1, 1.0]

LETTERS = "ABCDEFGH"


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"^(the|a|an) ", "", " ".join(re.findall(r"\w+", s)))


_PREFIX_RE = re.compile(r"^(?:the\s+)?(?:novel|film|book)\s+", flags=re.IGNORECASE)


def norm_stripped(s):
    """E1: strip ^(the )?(novel|film|book) prefix, THEN run norm() again."""
    s1 = norm(s)
    s2 = _PREFIX_RE.sub("", s1)
    return norm(s2)


def hit_expd(text, want, aliases):
    """Exact copy of Exp D step0.hit() unchanged (A6)."""
    t = norm(text) + " "
    return int(any(norm(x) and t.startswith(norm(x) + " ") for x in [want, *aliases]))


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def spelling_metrics(echo_raw, subject):
    """E1: report BOTH raw subject spelling metrics AND prefix-stripped title metrics."""
    raw_clean = echo_raw.split("\n")[0].strip().strip('"').strip("'").rstrip(".")
    a = norm(raw_clean)
    b = norm(subject)
    exact = int(a == b and len(b) > 0)
    cer = float(edit_distance(a, b) / max(1, len(b)))
    sim = float(difflib.SequenceMatcher(None, a, b).ratio())
    bucket = "exact" if exact else ("near" if sim >= 0.8 else "garbled")

    a_s = norm_stripped(raw_clean)
    b_s = norm_stripped(subject)
    exact_s = int(a_s == b_s and len(b_s) > 0)
    cer_s = float(edit_distance(a_s, b_s) / max(1, len(b_s)))
    sim_s = float(difflib.SequenceMatcher(None, a_s, b_s).ratio())
    bucket_s = "exact" if exact_s else ("near" if sim_s >= 0.8 else "garbled")

    return dict(
        echo_exact=exact,
        echo_cer=round(cer, 4),
        echo_sim=round(sim, 4),
        echo_bucket=bucket,
        echo_exact_stripped=exact_s,
        echo_cer_stripped=round(cer_s, 4),
        echo_sim_stripped=round(sim_s, 4),
        echo_bucket_stripped=bucket_s,
    )


def check_rss_limit(limit_gb=18.0):
    """E6: abort cleanly if process peak RSS exceeds limit_gb."""
    rss = peak_rss_gb()
    if rss > limit_gb:
        raise MemoryError(f"RSS {rss:.3f} GB exceeded cap {limit_gb:.1f} GB (E6)")
    return rss


@contextlib.contextmanager
def gpu_lock(poll_s=5.0, max_wait_s=1800.0, stop_dt=None, min_avail_gb=40.0):
    """Atomic mkdir GPU lock with bounded retry, stop_by & avail_mem checks before AND after lock (Round 6)."""
    if should_stop(stop_dt):
        raise InterruptedError(f"Stop-by deadline {stop_dt.strftime('%H:%M')} already reached before lock wait")
    check_avail_mem(min_avail_gb)
    t0 = time.time()
    warned = False
    while True:
        if should_stop(stop_dt):
            raise InterruptedError(f"Stop-by deadline {stop_dt.strftime('%H:%M')} reached while waiting for lock")
        try:
            os.mkdir(GPU_LOCK)
            break
        except FileExistsError:
            waited = time.time() - t0
            if waited > max_wait_s:
                raise TimeoutError(f"Timed out waiting for GPU lock {GPU_LOCK} after {waited:.1f}s")
            if not warned:
                print(f"[gpu_lock] waiting on {GPU_LOCK}...", flush=True)
                warned = True
            time.sleep(poll_s)
    t_acq = time.time()
    meta = dict(lock_wait_s=round(t_acq - t0, 2), lock_acquired_at=t_acq, lock_hold_s=0.0)
    try:
        if should_stop(stop_dt):
            raise InterruptedError(f"Stop-by deadline {stop_dt.strftime('%H:%M')} reached right after acquiring lock")
        avail_post = check_avail_mem(min_avail_gb)
        if warned:
            print(f"[gpu_lock] acquired after {meta['lock_wait_s']:.1f}s (avail={avail_post:.1f}GB)", flush=True)
        yield meta
    finally:
        meta["lock_hold_s"] = round(time.time() - t_acq, 2)
        try:
            os.rmdir(GPU_LOCK)
        except OSError as e:
            print(f"[gpu_lock] WARNING failed to remove {GPU_LOCK}: {e}", flush=True)
        print(f"[gpu_lock] released (wait={meta['lock_wait_s']:.1f}s, hold={meta['lock_hold_s']:.1f}s)", flush=True)


def load_local_model(model_id):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from mlx_lm import load
    return load(model_id)


def say(t0, *args):
    print(f"[{time.time() - t0:6.1f}s]", *args, flush=True)


# ---------------- Linear Map Family Bank (Exact float64 Closed Forms) ----------------

class LinearStats:
    """Centered sufficient statistics in float64 for fast exact fitting across all configs."""
    def __init__(self, X, Y):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        self.n, self.dx = X.shape
        self.dy = Y.shape[1]
        self.mx = X.mean(0)
        self.my = Y.mean(0)
        Xc = X - self.mx
        Yc = Y - self.my
        self.G = Xc.T @ Xc
        self.H = Yc.T @ Yc
        self.C = Xc.T @ Yc
        self.xx = float(np.trace(self.G))
        self.yy = float(np.trace(self.H))
        self.tr_g = self.xx / self.dx
        self.tr_h = self.yy / self.dy

    def scale_to_y(self, W):
        denom = float(np.einsum("ij,ij->", W, self.G @ W))
        if denom <= 1e-18:
            return W
        return W * np.sqrt(self.yy / denom)

    def save_stats(self, path, input_hash):
        """Atomic save of exact float64 sufficient statistics + input hash (E4)."""
        tmp = Path(str(path) + ".tmp.npz")
        np.savez(
            tmp,
            n=np.array([self.n], dtype=np.int64),
            dx=np.array([self.dx], dtype=np.int64),
            dy=np.array([self.dy], dtype=np.int64),
            mx=self.mx,
            my=self.my,
            G=self.G,
            H=self.H,
            C=self.C,
            xx=np.array([self.xx], dtype=np.float64),
            yy=np.array([self.yy], dtype=np.float64),
            tr_g=np.array([self.tr_g], dtype=np.float64),
            tr_h=np.array([self.tr_h], dtype=np.float64),
            input_hash=np.array([input_hash]),
        )
        os.replace(tmp, path)

    @classmethod
    def load_stats(cls, path, expected_hash):
        d = np.load(path, allow_pickle=False)
        got_hash = str(d["input_hash"][0])
        assert got_hash == expected_hash, f"Cached stats hash mismatch: {got_hash} != {expected_hash}"
        obj = cls.__new__(cls)
        obj.n = int(d["n"][0])
        obj.dx = int(d["dx"][0])
        obj.dy = int(d["dy"][0])
        obj.mx = d["mx"]
        obj.my = d["my"]
        obj.G = d["G"]
        obj.H = d["H"]
        obj.C = d["C"]
        obj.xx = float(d["xx"][0])
        obj.yy = float(d["yy"][0])
        obj.tr_g = float(d["tr_g"][0])
        obj.tr_h = float(d["tr_h"][0])
        return obj


def build_config_specs():
    """Exact pre-registered list of 101 configs: 11 full-rank + 90 low-rank."""
    full = []
    for lam in LAM_GRID:
        full.append(("ridge", lam, None))
        full.append(("ridge_scaled", lam, None))
    full.append(("rotation", None, None))

    low = []
    for r in RANK_GRID:
        low.append(("rot_r", None, r))
    for lam in LAM_GRID:
        for r in RANK_GRID:
            low.append(("rrr", lam, r))
            low.append(("rrr_scaled", lam, r))
    for gam in GAMMA_GRID:
        for r in RANK_GRID:
            low.append(("rcca", gam, r))
            low.append(("rcca_scaled", gam, r))
    return full, low


def config_name(spec):
    fam, hp, r = spec
    if fam == "rotation":
        return "rotation"
    if fam == "rot_r":
        return f"rot_r{r}"
    if r is None:
        return f"{fam}_lam{hp}"
    hp_tag = "gam" if fam.startswith("rcca") else "lam"
    return f"{fam}_{hp_tag}{hp}_r{r}"


def fit_all_weights(st, specs):
    """Fit every requested (family, hp, r) weight matrix exactly, reusing factorizations."""
    G, H, C = st.G, st.H, st.C
    dx, dy, n = st.dx, st.dy, st.n
    I_x = np.eye(dx, dtype=np.float64)
    I_y = np.eye(dy, dtype=np.float64)

    need_ridge = sorted({hp for f, hp, _ in specs if f in ("ridge", "ridge_scaled", "rrr", "rrr_scaled")})
    need_rcca = sorted({hp for f, hp, _ in specs if f in ("rcca", "rcca_scaled")})
    need_rot = any(f == "rotation" for f, _, _ in specs)
    need_rotr = any(f == "rot_r" for f, _, _ in specs)

    B_cache = {}
    V_cache = {}
    for lam in need_ridge:
        lbar = lam * st.tr_g
        M = G + lbar * I_x
        B = np.linalg.solve(M, C)
        B_cache[lam] = B
        if any(f in ("rrr", "rrr_scaled") and hp == lam for f, hp, _ in specs):
            # A2 EXACT ridge-RRR objective: top-r eigenvectors of B^T (G + lbar I) B = B^T C
            S = 0.5 * (B.T @ C + C.T @ B)
            _, V = np.linalg.eigh(S)  # ascending eigenvalues
            V_cache[lam] = V

    rot_full = None
    if need_rot:
        U, _, Vt = np.linalg.svd(C, full_matrices=False)
        scale = np.sqrt(st.yy / max(st.xx, 1e-18))
        rot_full = scale * (U @ Vt)

    Px_full = Py_full = None
    if need_rotr:
        _, ex = np.linalg.eigh(0.5 * (G + G.T))
        _, ey = np.linalg.eigh(0.5 * (H + H.T))
        Px_full, Py_full = ex, ey

    cca_cache = {}
    if need_rcca:
        Cxx0 = 0.5 * (G + G.T) / n
        Cyy0 = 0.5 * (H + H.T) / n
        Cxy = C / n
        ex_val, ex_vec = np.linalg.eigh(Cxx0)
        ey_val, ey_vec = np.linalg.eigh(Cyy0)
        ex_val = np.maximum(ex_val, 0.0)
        ey_val = np.maximum(ey_val, 0.0)
        for gam in need_rcca:
            gx = gam * (st.tr_g / n)
            gy = gam * (st.tr_h / n)
            ix_sqrt = ex_vec @ np.diag(1.0 / np.sqrt(ex_val + gx)) @ ex_vec.T
            iy_sqrt = ey_vec @ np.diag(1.0 / np.sqrt(ey_val + gy)) @ ey_vec.T
            K = ix_sqrt @ Cxy @ iy_sqrt
            U, _, _ = np.linalg.svd(K, full_matrices=False)
            cca_cache[gam] = (ix_sqrt, U, ix_sqrt @ Cxy)

    weights = {}
    for spec in specs:
        fam, hp, r = spec
        name = config_name(spec)
        if fam == "ridge":
            W = B_cache[hp]
        elif fam == "ridge_scaled":
            W = st.scale_to_y(B_cache[hp])
        elif fam == "rotation":
            W = rot_full
        elif fam == "rot_r":
            Px = Px_full[:, -r:]
            Py = Py_full[:, -r:]
            Cr = Px.T @ C @ Py
            U, _, Vt = np.linalg.svd(Cr, full_matrices=False)
            xr = float(np.trace(Px.T @ G @ Px))
            yr = float(np.trace(Py.T @ H @ Py))
            sc = np.sqrt(yr / max(xr, 1e-18))
            W = sc * (Px @ (U @ Vt) @ Py.T)
        elif fam == "rrr":
            Vr = V_cache[hp][:, -r:]
            W = B_cache[hp] @ (Vr @ Vr.T)
        elif fam == "rrr_scaled":
            Vr = V_cache[hp][:, -r:]
            W = st.scale_to_y(B_cache[hp] @ (Vr @ Vr.T))
        elif fam == "rcca":
            ix_sqrt, U, T = cca_cache[hp]
            Ur = U[:, :r]
            W = ix_sqrt @ (Ur @ (Ur.T @ T))
        elif fam == "rcca_scaled":
            ix_sqrt, U, T = cca_cache[hp]
            Ur = U[:, :r]
            W = st.scale_to_y(ix_sqrt @ (Ur @ (Ur.T @ T)))
        else:
            raise ValueError(f"Unknown family: {fam}")
        weights[name] = W.astype(np.float32)
    return weights


def apply_map(Z, mx, my, W):
    return ((Z.astype(np.float32) - mx.astype(np.float32)) @ W + my.astype(np.float32)).astype(np.float32)


def random_ortho_map(st, seed=0):
    rng = np.random.default_rng(seed)
    d = max(st.dx, st.dy)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    W = Q[: st.dx, : st.dy] * np.sqrt(st.yy / max(st.xx, 1e-18))
    return W.astype(np.float32)


# ---------------- Statistics & Calibration ----------------

def softmax_np(z, axis=-1):
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def kl_rows(p_true, q_pred, eps=1e-12):
    p = np.asarray(p_true, dtype=np.float64)
    p = p / np.sum(p, axis=-1, keepdims=True)
    q = np.clip(np.asarray(q_pred, dtype=np.float64), eps, 1.0)
    q = q / np.sum(q, axis=-1, keepdims=True)
    mask = p > 0
    out = np.zeros_like(p)
    out[mask] = p[mask] * np.log(p[mask] / q[mask])
    return np.sum(out, axis=-1)


def brier_rows(h_star, q_pred):
    q = np.asarray(q_pred, dtype=np.float64)
    y = np.zeros_like(q)
    y[np.arange(len(h_star)), np.asarray(h_star, dtype=int)] = 1.0
    return np.sum((q - y) ** 2, axis=-1)


def fit_temperature(log_probs, p_true):
    """Single scalar temperature T > 0 fitted on validation ONLY minimizing mean KL(p* || softmax(log_p / T))."""
    lp = np.asarray(log_probs, dtype=np.float64)
    p = np.asarray(p_true, dtype=np.float64)

    def obj(t):
        return float(np.mean(kl_rows(p, softmax_np(lp / t, axis=-1))))

    grid = np.geomspace(0.05, 20.0, 81)
    best_t = float(grid[int(np.argmin([obj(t) for t in grid]))])
    # Local golden-section refinement around best_t
    lo, hi = max(0.05, best_t / 1.5), min(20.0, best_t * 1.5)
    phi = (5 ** 0.5 - 1) / 2
    for _ in range(30):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if obj(c) < obj(d):
            hi = d
        else:
            lo = c
    t_opt = 0.5 * (lo + hi)
    return float(t_opt), float(obj(t_opt))


def boot_ci(values, clusters, ci=0.95, B=4000, seed=0):
    """Clustered bootstrap mean and percentile CI. ci=0.975 for Bonferroni (2 tests)."""
    v = np.asarray(values, dtype=np.float64)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    n_c = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    means = np.empty(B, dtype=np.float64)
    for b in range(B):
        w = np.bincount(rng.integers(0, n_c, size=n_c), minlength=n_c)[inv].astype(np.float64)
        means[b] = float(np.dot(w, v) / max(np.sum(w), 1e-12))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(means, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return [float(np.mean(v)), float(lo), float(hi)]
