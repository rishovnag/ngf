"""Factored SPD state: Sigma(s) = U diag(e^lambda) U^T + diag(e^d).

s = ([U], lambda, d) with [U] in Gr(N, k), lambda in R^k (log
top-eigenvalues), d in R^N (log idiosyncratic variances). The
reconstruction is positive definite by construction for every s — no
projection, clipping, or repair step exists anywhere in the model.

Pi (`decompose`) maps an observed SPD matrix to the state coordinates by
truncated eigendecomposition; it is always applied under torch.no_grad()
semantics at the call site (observations are data — no gradient flows
through Pi).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class State:
    U: torch.Tensor        # (..., N, k) orthonormal
    lam: torch.Tensor      # (..., k)    log eigenvalues, descending
    d: torch.Tensor        # (..., N)    log residual diagonal

    def detach(self) -> "State":
        return State(self.U.detach(), self.lam.detach(), self.d.detach())

    def to(self, *args, **kw) -> "State":
        return State(self.U.to(*args, **kw), self.lam.to(*args, **kw),
                     self.d.to(*args, **kw))


def reconstruct(s: State) -> torch.Tensor:
    """Sigma(s) = U diag(e^lam) U^T + diag(e^d). PD by construction."""
    low = (s.U * torch.exp(s.lam).unsqueeze(-2)) @ s.U.transpose(-2, -1)
    return low + torch.diag_embed(torch.exp(s.d))


@torch.no_grad()
def decompose(Sigma: torch.Tensor, k: int,
              eig_floor: float = 1e-10,
              resid_floor: float = 1e-10) -> State:
    """Pi: truncated eigendecomposition of an observed SPD matrix.

    Returns top-k eigenvectors (descending eigenvalues), log top-k
    eigenvalues, and the log of the diagonal of the residual
    Sigma - U Lam U^T (floored). The off-diagonal residual mass discarded
    is bounded in operator norm by the (k+1)-th eigenvalue.
    """
    w, V = torch.linalg.eigh(Sigma)                    # ascending
    w = w.flip(-1)
    V = V.flip(-1)
    U = V[..., :k]
    lam_lin = w[..., :k].clamp_min(eig_floor)
    low = (U * lam_lin.unsqueeze(-2)) @ U.transpose(-2, -1)
    resid = torch.diagonal(Sigma - low, dim1=-2, dim2=-1)
    return State(U=U, lam=torch.log(lam_lin),
                 d=torch.log(resid.clamp_min(resid_floor)))


def qlike(H: torch.Tensor, Sigma_obs: torch.Tensor) -> torch.Tensor:
    """Multivariate QLIKE (Patton-robust orientation):

        L(H, Sigma) = tr(H^{-1} Sigma) - log det(H^{-1} Sigma) - N  >= 0,

    which vanishes iff H = Sigma. H is the (PD-by-construction) forecast;
    Sigma the noisy proxy. Uses Cholesky solves; returns shape (...,).
    """
    N = H.shape[-1]
    L = torch.linalg.cholesky(H)
    HinvS = torch.cholesky_solve(Sigma_obs, L)
    trace = torch.diagonal(HinvS, dim1=-2, dim2=-1).sum(-1)
    logdet_H = 2.0 * torch.log(
        torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    # log det Sigma_obs via Cholesky (proxy must be PD; conditioning of the
    # proxy is reported by scripts/build_rcov.py)
    Ls = torch.linalg.cholesky(Sigma_obs)
    logdet_S = 2.0 * torch.log(
        torch.diagonal(Ls, dim1=-2, dim2=-1)).sum(-1)
    return trace - (logdet_S - logdet_H) - N
