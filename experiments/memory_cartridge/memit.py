"""Pure NumPy float64 multi-layer MEMIT + contrastive key solver (zero GPU dependency).
Recovers Thread 3's exact whiten() at M=1, beta=0, center=False, rho=0."""
import numpy as np

def build_preconditioner(C_neu, C_bg=None, beta=0.0, lam=0.01, inplace=False):
    """C_0 = C_neu + beta * (tr(C_neu)/tr(C_bg)) * C_bg + lam * (tr(C_neu)/d) * I (float64)."""
    C_neu = np.asarray(C_neu, dtype=np.float64)
    d = C_neu.shape[0]
    tr_neu = float(np.trace(C_neu))
    C0 = C_neu if inplace else C_neu.copy()
    if C_bg is not None and beta > 0.0:
        C_bg = np.asarray(C_bg, dtype=np.float64)
        tr_bg = float(np.trace(C_bg))
        if tr_bg > 0.0:
            C0 += float(beta) * (tr_neu / tr_bg) * C_bg
    C0[np.diag_indices(d)] += float(lam) * (tr_neu / d)
    return C0

def center_keys(K, rels, mu_bg=None):
    """Optional relation-matched background centroid subtraction."""
    K = np.asarray(K, dtype=np.float64)
    if mu_bg is None:
        return K
    out = K.copy()
    for i, rel in enumerate(rels):
        out[i] -= np.asarray(mu_bg[rel], dtype=np.float64)
    return out

def solve_inv_precond(C0, K):
    """Returns Z = K @ C0^{-1} (N x d_ff) in float64 using Cholesky with solve fallback."""
    K = np.asarray(K, dtype=np.float64)
    try:
        L = np.linalg.cholesky(C0)
        Y = np.linalg.solve(L, K.T)
        Z = np.linalg.solve(L.T, Y).T
        return Z
    except np.linalg.LinAlgError:
        return np.linalg.solve(C0, K.T).T

def cholesky_factor(C0):
    """Compute Cholesky L of C0 once per layer for fast repeated solves across sweeps."""
    return np.linalg.cholesky(C0)

def solve_with_chol(L, K):
    """Z = K @ (L L^T)^{-1} in float64."""
    K = np.asarray(K, dtype=np.float64)
    Y = np.linalg.solve(L, K.T)
    return np.linalg.solve(L.T, Y).T

def solve_dual_from_Z(Z, K, rho=0.0):
    """Exact dual Woodbury MEMIT normal equation:
    G = Z @ K^T  (N x N)
    K_eff = (G + rho * mean(diag(G)) * I_N)^{-1} @ Z  (N x d_ff)
    Then ΔW = R^T @ K_eff satisfies ΔW @ K^T = R^T @ (G (G + dI)^{-1}) -> R^T as rho -> 0.
    """
    Z = np.asarray(Z, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    N = K.shape[0]
    G = Z @ K.T
    if N == 1:
        denom = float(G[0, 0]) * (1.0 + float(rho))
        return (Z / denom).astype(np.float32), G
    scale = float(np.mean(np.diag(G)))
    reg = float(rho) * max(scale, 1e-12)
    G_reg = G.copy()
    G_reg[np.diag_indices(N)] += reg
    K_eff = np.linalg.solve(G_reg, Z)
    return K_eff.astype(np.float32), G

def solve_dual(C0, K, rho=0.0, L=None):
    Z = solve_inv_precond(C0, K) if L is None else solve_with_chol(L, K)
    return solve_dual_from_Z(Z, K, rho=rho)

def single_whiten_keys(C0, K, rho=0.0, L=None):
    """Independent per-entity rank-1 whitened keys (no cross-edit Gram solve)."""
    Z = solve_inv_precond(C0, K) if L is None else solve_with_chol(L, K)
    K = np.asarray(K, dtype=np.float64)
    denom = (Z * K).sum(axis=1, keepdims=True) * (1.0 + float(rho))
    return (Z / denom).astype(np.float32)

def dense_delta_W(D, K_eff):
    """ΔW = D^T @ K_eff (d_model x d_ff, float32)."""
    return (np.asarray(D, dtype=np.float64).T @ np.asarray(K_eff, dtype=np.float64)).astype(np.float32)
