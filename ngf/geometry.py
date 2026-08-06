"""Riemannian geometry primitives: Grassmann Gr(N, k) and SPD manifolds.

All operations are batched torch implementations (leading batch dims
broadcast). Points on Gr(N, k) are represented by orthonormal N×k
matrices U; all statistics computed here are invariant to U -> U R,
R in O(k), which the unit tests assert.

References:
  Edelman, Arias & Smith (1998) for the Grassmann Exp/Log;
  Pennec, Fillard & Ayache (2006) for the affine-invariant SPD metric;
  Arsigny et al. (2007) for the Log-Euclidean metric.
"""
from __future__ import annotations

import torch

_EPS = 1e-12


# ═══════════════════════════════════════════════════════════════════════════
# Orthonormalization
# ═══════════════════════════════════════════════════════════════════════════

def qr_retract(U: torch.Tensor) -> torch.Tensor:
    """Re-orthonormalize columns via QR with sign fix (batched)."""
    Q, R = torch.linalg.qr(U)
    # Fix signs so the map is deterministic (diag(R) > 0)
    d = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    d = torch.where(d == 0, torch.ones_like(d), d)
    return Q * d.unsqueeze(-2)


def _svd_dummy(X: torch.Tensor) -> torch.Tensor:
    """A fixed full-rank matrix with distinct singular values, matching
    X's trailing shape — substituted under the mask in safe-where SVD
    branches so the unselected branch has finite gradients."""
    n, k = X.shape[-2], X.shape[-1]
    E = torch.zeros(n, k, dtype=X.dtype, device=X.device)
    for i in range(k):
        E[i, i] = 1.0 + i
    return E.expand_as(X)


# ═══════════════════════════════════════════════════════════════════════════
# Grassmann manifold Gr(N, k)
# ═══════════════════════════════════════════════════════════════════════════

def principal_angles(U1: torch.Tensor, U2: torch.Tensor) -> torch.Tensor:
    """Principal angles theta_i = arccos sigma_i(U1^T U2), shape (..., k).

    The arccos argument is clamped with a dtype-aware epsilon for
    differentiability at coincident subspaces (paper, Appendix A); the
    clamp induces a distance floor of order sqrt(2 eps).
    """
    s = torch.linalg.svdvals(U1.transpose(-2, -1) @ U2)
    eps = 1e-7 if s.dtype == torch.float32 else 1e-14
    return torch.arccos(s.clamp(-1.0 + eps, 1.0 - eps))


def grassmann_dist(U1: torch.Tensor, U2: torch.Tensor) -> torch.Tensor:
    """Geodesic distance d_Gr = ||theta||_2, shape (...,)."""
    return principal_angles(U1, U2).norm(dim=-1)


def grassmann_log(U1: torch.Tensor, U2: torch.Tensor) -> torch.Tensor:
    """Log map: horizontal tangent Delta at [U1] pointing toward [U2].

    M = (I - U1 U1^T) U2 (U1^T U2)^{-1};  M = Q S V^T (thin SVD);
    Log_{U1}(U2) = Q arctan(S) V^T.   (Edelman et al., Thm 2.3 form)

    Valid inside the injectivity radius (all principal angles < pi/2,
    i.e. U1^T U2 nonsingular).
    """
    K = U1.transpose(-2, -1) @ U2                       # (..., k, k)
    # Solve on the right: M K = (U2 - U1 K)  =>  M = (U2 - U1 K) K^{-1}
    M = torch.linalg.solve(K, U2 - U1 @ K, left=False)
    # Small-angle branch: Log = M + O(theta^3); avoids the degenerate-SVD
    # backward (NaN gradients at coincident subspaces).
    small = (M.flatten(-2).norm(dim=-1) < 1e-6)[..., None, None]
    M_safe = torch.where(small, _svd_dummy(M), M)
    Q, S, Vh = torch.linalg.svd(M_safe, full_matrices=False)
    Delta = (Q * torch.arctan(S).unsqueeze(-2)) @ Vh
    return torch.where(small, M, Delta)


def grassmann_exp(U: torch.Tensor, Delta: torch.Tensor) -> torch.Tensor:
    """Exponential map along horizontal tangent Delta (thin SVD Delta = Q S V^T):

        Exp_U(Delta) = U V cos(S) V^T + Q sin(S) V^T,

    followed by a QR re-orthonormalization for numerical hygiene (does not
    change the subspace).
    """
    # Small-step branch: QR retraction U + Delta (exact at Delta = 0,
    # agrees with Exp to 2nd order); avoids degenerate-SVD backward NaNs
    # at the zero-initialized heads.
    small = (Delta.flatten(-2).norm(dim=-1) < 1e-6)[..., None, None]
    D_safe = torch.where(small, _svd_dummy(Delta), Delta)
    Q, S, Vh = torch.linalg.svd(D_safe, full_matrices=False)
    cos = torch.cos(S).unsqueeze(-2)
    sin = torch.sin(S).unsqueeze(-2)
    out = (U @ Vh.transpose(-2, -1)) * cos @ Vh + (Q * sin) @ Vh
    return qr_retract(torch.where(small, U + Delta, out))


def horizontal_project(U: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Project an ambient N×k matrix W to the horizontal space at U:
    Delta = (I - U U^T) W."""
    return W - U @ (U.transpose(-2, -1) @ W)


def procrustes_align(U_obs: torch.Tensor, U_ref: torch.Tensor) -> torch.Tensor:
    """Gauge-align U_obs to U_ref over O(k):

        R* = argmin_{R in O(k)} ||U_obs R - U_ref||_F,

    solved by the orthogonal Procrustes SVD of U_obs^T U_ref. Preserves
    span([U_obs]); fixes column identity so that eigenvalue channels
    correspond across time.
    """
    W, _, Zh = torch.linalg.svd(U_obs.transpose(-2, -1) @ U_ref)
    return U_obs @ (W @ Zh)


# ═══════════════════════════════════════════════════════════════════════════
# SPD manifold S_N^{++}
# ═══════════════════════════════════════════════════════════════════════════

def _sym(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.transpose(-2, -1))


def spd_logm(A: torch.Tensor) -> torch.Tensor:
    w, V = torch.linalg.eigh(_sym(A))
    return (V * torch.log(w.clamp_min(_EPS)).unsqueeze(-2)) @ V.transpose(-2, -1)


def spd_expm(A: torch.Tensor) -> torch.Tensor:
    w, V = torch.linalg.eigh(_sym(A))
    return (V * torch.exp(w).unsqueeze(-2)) @ V.transpose(-2, -1)


def spd_sqrtm(A: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    w, V = torch.linalg.eigh(_sym(A))
    w = w.clamp_min(_EPS)
    p = torch.rsqrt(w) if inverse else torch.sqrt(w)
    return (V * p.unsqueeze(-2)) @ V.transpose(-2, -1)


def spd_dist_le(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Log-Euclidean distance ||log A - log B||_F."""
    return (spd_logm(A) - spd_logm(B)).norm(dim=(-2, -1))


def spd_dist_ai(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Affine-invariant distance ||log(A^{-1/2} B A^{-1/2})||_F."""
    Ai = spd_sqrtm(A, inverse=True)
    return spd_logm(Ai @ B @ Ai).norm(dim=(-2, -1))


def spd_geodesic(A: torch.Tensor, B: torch.Tensor, t: float,
                 metric: str = "LE") -> torch.Tensor:
    """Point at parameter t on the geodesic from A (t=0) to B (t=1)."""
    if metric == "LE":
        return spd_expm((1 - t) * spd_logm(A) + t * spd_logm(B))
    if metric == "AI":
        As = spd_sqrtm(A)
        Ai = spd_sqrtm(A, inverse=True)
        mid = spd_expm(t * spd_logm(Ai @ B @ Ai))
        return _sym(As @ mid @ As)
    raise ValueError(f"unknown metric {metric!r}")
