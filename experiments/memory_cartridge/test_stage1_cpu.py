"""CPU-only unit tests for Stage 1 (ZERO GPU / Metal calls!)."""
import json, sys, tempfile
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import stage1

def test_no_grads():
    src = (H / "stage1.py").read_text()
    assert "value_and_grad" not in src and "mlx.optimizers" not in src
    print("[ok] stage1.py has zero gradient calls")

def test_windows_covered():
    for qe in stage1.Q_ENDS:
        for M, pw in stage1.P_WINS.items():
            qw = stage1.q_win(qe, M)
            assert len(qw) == len(pw) == M
            assert all(q in stage1.Q_ALL for q in qw), qw
            assert all(p in stage1.P_ALL for p in pw), pw
    for qe in stage1.A_Q_ENDS:
        qw = stage1.q_win(qe, 4)
        assert all(q in stage1.A_Q_LAYS for q in qw), qw
    print("[ok] all Qwen & Phi windows covered cleanly")

def test_fit_map_recovery():
    rng = np.random.default_rng(123)
    d = 32
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    s = 2.5
    X = rng.normal(size=(300, d)) + 3.0
    Y = (X - X.mean(0)) @ (s * Q) - 1.5
    for kind in ("rotation", "ridge_scaled"):
        M = stage1.fit_map(X, Y, kind)
        pred = stage1.apply_map(M, X)
        err = np.sqrt(((pred - Y) ** 2).mean())
        tol = 1e-3 if kind == "rotation" else 0.5
        assert err < tol, f"{kind} recovery err={err}"
    # Weighting=1 matches unweighted exactly
    M0 = stage1.fit_map(X, Y, "rotation", weights=None)
    M1 = stage1.fit_map(X, Y, "rotation", weights=np.ones(len(X)))
    assert np.allclose(M0["W"], M1["W"], atol=1e-5)
    assert np.allclose(M0["mx"], M1["mx"], atol=1e-5)
    print("[ok] fit_map rotation & ridge_scaled recovery + weighting identity")

def test_cos_mean():
    A = np.array([[1.0, 0.0], [0.0, 2.0]])
    B = np.array([[1.0, 0.0], [0.0, -2.0]])
    assert abs(stage1.cos_mean(A, B) - 0.0) < 1e-9
    assert abs(stage1.cos_mean(A, A) - 1.0) < 1e-9
    print("[ok] cos_mean exact")

if __name__ == "__main__":
    test_no_grads()
    test_windows_covered()
    test_fit_map_recovery()
    test_cos_mean()
    print("ALL STAGE 1 CPU TESTS PASSED")
