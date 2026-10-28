"""Banded / sector-block off-diagonal residual correction.

The v1 observation map Pi_k discards the off-diagonal residual
Sigma_obs - Sigma(Pi_k(Sigma_obs)); the representation-floor diagnostic
priced that discard at +0.85 QLIKE on the winning forecaster (Panel A,
h = 1). This module puts a structured part of it back:

    H = H_prior + tau * c * E_t,

where E_t is a recursively smoothed estimate of the *masked* residual
(band or sector-block support), c a learnable amplitude, and tau a
per-matrix Gershgorin damping factor that guarantees positive
definiteness (Prop. 2 of the v2 paper):

    Lemma. Let H_prior be symmetric with lambda_min(H_prior) >= m > 0,
    and E symmetric with zero diagonal and max row sum
    r = max_i sum_j |E_ij|. For tau = min(1, rho * m / r), rho < 1:
        H_prior + tau E >= (1 - rho) m I > 0.
    Proof: by Gershgorin, the spectrum of tau E lies in
    [-tau r, tau r] and tau r <= rho m, so
    lambda_min(H_prior + tau E) >= m - rho m.

For the factored prior Sigma(s) = U diag(e^lam) U^T + diag(e^d), the
closed-form bound m = min_i e^{d_i} is used (the low-rank term is PSD).
For a general PD prior (the FC+BR composition), m is computed by eigh
and detached — tau is a numerical safeguard, treated as a constant in
the backward pass, and its activation rate is reported by the driver.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ngf.state import State, reconstruct

_EPS = 1e-30


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


# ═══════════════════════════════════════════════════════════════════════════
# Masks
# ═══════════════════════════════════════════════════════════════════════════

def band_mask(N: int, bandwidth: int, dtype=torch.float64,
              device=None) -> torch.Tensor:
    """Off-diagonal band: mask_ij = 1 iff 0 < |i - j| <= bandwidth."""
    idx = torch.arange(N, device=device)
    dist = (idx[:, None] - idx[None, :]).abs()
    return ((dist > 0) & (dist <= bandwidth)).to(dtype)


def sector_mask(labels, dtype=torch.float64, device=None) -> torch.Tensor:
    """Off-diagonal same-sector support: mask_ij = 1 iff i != j and
    label_i == label_j. With the panel ordered by sector this is a
    block-banded mask; it needs no asset ordering to be meaningful."""
    lab = torch.as_tensor(list(labels), device=device)
    same = (lab[:, None] == lab[None, :])
    eye = torch.eye(len(lab), dtype=torch.bool, device=device)
    return (same & ~eye).to(dtype)


def make_mask(cfg: dict, N: int, dtype=torch.float64,
              device=None) -> torch.Tensor:
    if cfg["band_mode"] == "bandwidth":
        return band_mask(N, int(cfg["bandwidth"]), dtype, device)
    if cfg["band_mode"] == "sector":
        labels = cfg["sector_labels"]
        if len(labels) != N:
            raise ValueError(
                f"sector_labels has {len(labels)} entries for N = {N}")
        return sector_mask(labels, dtype, device)
    raise ValueError(f"unknown band_mode {cfg['band_mode']!r}")


# ═══════════════════════════════════════════════════════════════════════════
# Residual observation and PD safeguard
# ═══════════════════════════════════════════════════════════════════════════

def masked_residual(Sigma_obs: torch.Tensor, obs_state: State,
                    mask: torch.Tensor) -> torch.Tensor:
    """Masked off-diagonal residual of an observation:
    (Sigma_obs - Sigma(Pi_k(Sigma_obs))) restricted to the mask.
    Symmetric with zero diagonal by construction of the mask."""
    R = Sigma_obs - reconstruct(obs_state)
    return R * mask


def gershgorin_tau(lam_min_lb: torch.Tensor, E: torch.Tensor,
                   rho: float) -> torch.Tensor:
    """Per-matrix damping tau = min(1, rho * m / max_row_sum(|E|)).

    lam_min_lb: (...,) lower bound m on lambda_min of the prior;
    E: (..., N, N) symmetric zero-diagonal correction. Returns (...,).
    """
    row = E.abs().sum(dim=-1).amax(dim=-1)                 # (...,)
    return torch.clamp(rho * lam_min_lb / (row + _EPS), max=1.0)


class ResidualCorrector(nn.Module):
    """Recursive smoother of the masked residual with learnable gain and
    amplitude, plus the Gershgorin PD safeguard.

        E_t = (1 - gamma_E) E_{t-1} + gamma_E * R_t^mask
        H   = H_prior + tau * c * E_t
    """

    def __init__(self, N: int, cfg: dict):
        super().__init__()
        self.register_buffer("mask", make_mask(cfg, N))
        self.rho = float(cfg["band_rho"])
        if not 0.0 < self.rho < 1.0:
            raise ValueError("band_rho must lie in (0, 1)")
        self.gamma_logit = nn.Parameter(
            torch.tensor(_logit(float(cfg["band_gamma_init"])),
                         dtype=torch.float64))
        # amplitude c = softplus(raw); raw init so that c = 1
        raw0 = math.log(math.e - 1.0)
        self.c_raw = nn.Parameter(
            torch.tensor(raw0, dtype=torch.float64),
            requires_grad=bool(cfg.get("band_scale_learnable", True)))

    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma_logit)

    def amplitude(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.c_raw)

    def init_state(self, like: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(like)

    def step(self, E: torch.Tensor, Sigma_obs: torch.Tensor,
             obs_state: State) -> torch.Tensor:
        R = masked_residual(Sigma_obs, obs_state, self.mask)
        g = self.gamma().to(E.dtype)
        return (1.0 - g) * E + g * R

    def correct(self, H_prior: torch.Tensor, E: torch.Tensor,
                lam_min_lb: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the damped correction. If lam_min_lb is None it is
        computed by eigh on a detached copy of H_prior (safeguard only —
        no gradient flows through tau). Returns (H, tau)."""
        Delta = self.amplitude() * E
        if lam_min_lb is None:
            lam_min_lb = torch.linalg.eigvalsh(
                H_prior.detach())[..., 0].clamp_min(_EPS)
        tau = gershgorin_tau(lam_min_lb.detach()
                             if lam_min_lb.requires_grad else lam_min_lb,
                             Delta.detach(), self.rho)
        return H_prior + tau[..., None, None] * Delta, tau


def factored_lam_min_lb(s: State) -> torch.Tensor:
    """Closed-form lower bound min_i e^{d_i} <= lambda_min(Sigma(s))."""
    return torch.exp(s.d).amin(dim=-1)
