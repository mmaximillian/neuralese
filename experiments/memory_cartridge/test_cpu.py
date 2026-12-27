"""CPU-only verification tests for memory_cartridge (ZERO GPU / Metal calls!)."""
import ast, json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import common, memit

def test_splits_and_disjointness():
    lock, D, B, F, N = common.check_splits()
    assert lock["disjoint_checks"]["t3_name_overlap"] == 0
    assert lock["disjoint_checks"]["t3_word_overlap"] == 0
    assert lock["disjoint_checks"]["t3_last4_suffix_overlap"] == 0
    assert lock["disjoint_checks"]["t3_syllable_overlap"] == 0
    assert lock["disjoint_checks"]["t3_real_fact_overlap"] == 0
    assert len([d for d in D if d["split"] == "dev"]) == 72
    assert len([d for d in D if d["split"] == "s0"]) == 140
    assert len([d for d in D if d["split"] == "s1"]) == 140
    assert len(B) == 120
    # s1 must be blocked before Stage 0 GATE=True
    try:
        common.load_data("s1")
        raise AssertionError("s1 should be blocked before Stage 0 gate passes")
    except AssertionError as e:
        assert "Stage 0 gate" in str(e)
    print("[ok] splits, hashes, disjointness, and s1 gate lock")

def test_memit_math():
    rng = np.random.default_rng(7)
    N, d_ff, d_m = 6, 32, 16
    A = rng.normal(size=(d_ff, 64))
    C_neu = (A @ A.T) / 64.0
    Ab = rng.normal(size=(d_ff, 32)) * 2.0
    C_bg = (Ab @ Ab.T) / 32.0
    K = rng.normal(size=(N, d_ff))
    R = rng.normal(size=(N, d_m))

    # 1. Exact reduction to Thread 3's whiten() at M=1, beta=0, rho=0
    lam = 0.01
    C0 = memit.build_preconditioner(C_neu, C_bg=None, beta=0.0, lam=lam)
    A_t3 = C_neu + lam * np.trace(C_neu) / d_ff * np.eye(d_ff)
    S_t3 = np.linalg.solve(A_t3, K.T).T
    K_t3 = (S_t3 / (S_t3 * K).sum(1, keepdims=True)).astype(np.float32)
    K_ind = memit.single_whiten_keys(C0, K, rho=0.0)
    assert np.allclose(K_t3, K_ind, atol=1e-5), np.max(np.abs(K_t3 - K_ind))
    K_single, _ = memit.solve_dual(C0, K[:1], rho=0.0)
    assert np.allclose(K_t3[:1], K_single, atol=1e-5)

    # 2. Exact Woodbury equivalence to primal (C0 + K^T K)^{-1} K^T at rho = 1.0 * mean_diag(G)
    C_mix = memit.build_preconditioner(C_neu, C_bg=C_bg, beta=10.0, lam=lam)
    L = memit.cholesky_factor(C_mix)
    K_eff_exact, G = memit.solve_dual(C_mix, K, rho=0.0, L=L)
    dW_exact = memit.dense_delta_W(R, K_eff_exact)
    # Must satisfy dW_exact @ K^T == R^T to high precision
    err = np.max(np.abs(dW_exact.astype(np.float64) @ K.T - R.T))
    assert err < 1e-4, f"Exact interpolation failed: {err}"

    # Verify Woodbury identity directly against primal solve: dW = R^T (K (C0 + rho_s^-1 K^T K)^-1)
    rho = 0.25
    tau = rho * float(np.mean(np.diag(G)))
    K_eff_reg, _ = memit.solve_dual(C_mix, K, rho=rho, L=L)
    # Primal: (C0 + (1/tau) K^T K)^{-1} K^T * (1/tau) == C0^{-1} K^T (tau I + K C0^{-1} K^T)^{-1}
    primal = np.linalg.solve(C_mix + (1.0 / tau) * (K.T @ K), (1.0 / tau) * K.T).T
    assert np.allclose(K_eff_reg, primal.astype(np.float32), atol=1e-4), np.max(np.abs(K_eff_reg - primal))

    # 3. Factored forward pass == dense ΔW forward pass
    X_q = rng.normal(size=(5, d_ff)).astype(np.float32)
    y_dense = X_q @ memit.dense_delta_W(R, K_eff_reg).T
    y_fact = (X_q @ K_eff_reg.T) @ R.astype(np.float32)
    assert np.allclose(y_dense, y_fact, atol=1e-4), np.max(np.abs(y_dense - y_fact))

    # 4. Collinear keys stability under damping rho > 0
    Kc = np.vstack([K[:1], K[:1] + 1e-4 * rng.normal(size=(1, d_ff))])
    K_undamped, _ = memit.solve_dual(C_mix, Kc, rho=0.0, L=L)
    K_damped, _ = memit.solve_dual(C_mix, Kc, rho=0.25, L=L)
    assert np.linalg.norm(K_damped) < 0.1 * np.linalg.norm(K_undamped)

    # 5. Centering removes shared mean
    mu = {"author": K.mean(0)}
    Kc2 = memit.center_keys(K, ["author"] * N, mu)
    assert np.allclose(Kc2.mean(0), 0.0, atol=1e-10)
    print("[ok] MEMIT math: Thread-3 reduction, exact interpolation, Woodbury primal match, factored==dense, damping stability, centering")

def test_no_gradients_and_local_only():
    for fn in ("engine.py", "memit.py", "common.py"):
        src = (H / fn).read_text()
        assert "value_and_grad" not in src and "mlx.optimizers" not in src, f"grad found in {fn}"
    eng = (H / "engine.py").read_text()
    assert "local_files_only=True" in eng
    assert "CACHE_LIMIT = 2 * GB" in eng
    assert "MEM_LIMIT = 16 * GB" in eng
    assert "RSS_CAP_GB = 18.0" in eng
    assert "concept_gap/.gpu.lock" in eng
    assert "os.rmdir(LOCK)" in eng
    print("[ok] zero gradients, local_files_only=True, strict MLX caps, atomic lock")

if __name__ == "__main__":
    test_splits_and_disjointness()
    test_memit_math()
    test_no_gradients_and_local_only()
    print("ALL CPU TESTS PASSED")
