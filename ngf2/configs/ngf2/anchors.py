"""Full-cone smoothing anchors: trained memory in the uncompressed cone.

The v1 SPD-SRU result de-risked the thesis that *trained smoothing in
the uncompressed cone* can beat a memoryless EWMA (it does, at h = 5).
The anchor here is the minimal such object: a recursive exponential
smoother of the raw observed RCOV with a *learnable* forgetting gain,
maintained either in the cone directly ("linear") or in log space
("log", the Log-Euclidean Frechet-mean recursion, i.e. exactly the
one-timescale limit of the SPD-SRU memory).

Nesting (tested): with anchor_space = "linear" and gamma frozen at
1 - lambda, the anchor state after seeing block t equals the
RiskMetrics EWMA forecast of block t+1 (same recursion, same
initialization at Sigma_0 as ngf.baselines.ewma_forecast).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ngf.geometry import spd_expm, spd_logm


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class ConeAnchor(nn.Module):
    """Recursive full-cone smoother A_t = (1-gamma) A_{t-1} + gamma M(Sigma_t),

    with M = id (linear) or M = logm (log space), and gamma = sigmoid of a
    learnable logit (frozen if anchor_gamma_learnable = False).

    The anchor state is PD by construction in linear space (convex
    combinations of PD matrices) and PD after expm in log space.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.space = cfg["anchor_space"]
        if self.space not in ("linear", "log"):
            raise ValueError(f"unknown anchor_space {self.space!r}")
        g0 = float(cfg["anchor_gamma_init"])
        self.gamma_logit = nn.Parameter(
            torch.tensor(_logit(g0), dtype=torch.float64),
            requires_grad=bool(cfg["anchor_gamma_learnable"]))

    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma_logit)

    def init_state(self, Sigma0: torch.Tensor) -> torch.Tensor:
        """Anchor state from the first observation (matches the v1 EWMA
        baseline's initialization at Sigma_0)."""
        return spd_logm(Sigma0) if self.space == "log" else Sigma0

    def step(self, A: torch.Tensor, Sigma_obs: torch.Tensor) -> torch.Tensor:
        g = self.gamma().to(A.dtype)
        M = spd_logm(Sigma_obs) if self.space == "log" else Sigma_obs
        return (1.0 - g) * A + g * M

    def reconstruct(self, A: torch.Tensor) -> torch.Tensor:
        """Map the anchor state to a PD matrix in the cone."""
        return spd_expm(A) if self.space == "log" else A
