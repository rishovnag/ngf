"""The Cone-Fusion Filter (NGF-FC): full-cone measurement fusion with the
factored state as a prior rather than a constraint.

v1 NGF forecasts Sigma(s_{t+1|t}) — the forecast *lives in* the rank-k
plus-diagonal family, and the representation-floor diagnostic showed
that family membership itself costs +0.85 QLIKE against the winning
smoother at h = 1 (the compression tax). Here the factored filter is
kept intact as the structured, interpretable backbone — its filtered
subspace still powers the readouts — but the *forecast* is a gated
combination in the full SPD cone:

    H_{t+1} = (1 - beta_t) * Sigma(s_{t+1|t})  +  beta_t * A_t     (linear)
    H_{t+1} = expm((1-beta_t) logm Sigma(s_{t+1|t}) + beta_t logm A_t)  (log)

with A_t the trained full-cone anchor (ngf2.anchors) and beta_t in (0,1)
emitted by a gain network reading the base filter's hidden state and
cheap prior/anchor divergence features. Positive definiteness is by
construction in both fuse spaces (convex combination in the cone;
exp of a symmetric matrix).

Nesting (Prop. 1 of the v2 paper, asserted in tests):
  beta -> 0                          : exactly v1 NGF;
  beta -> 1, linear anchor, gamma
    frozen at 1 - lambda             : exactly the RiskMetrics EWMA
                                       baseline of the v1 protocol.
The zero-initialized gain head starts the filter at beta = 1/2, midway
between its two nested endpoints — the same stability-prior mechanism
as v1's zero-initialized transition heads.

Optionally composes with the banded residual correction (variant
"fcbr"): H <- H + tau * c * E_t (ngf2.banded).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ngf.model import NGF
from ngf.geometry import spd_expm, spd_logm
from ngf.state import State, decompose, qlike, reconstruct

from .anchors import ConeAnchor
from .banded import ResidualCorrector, factored_lam_min_lb


def _zero_linear(in_f: int, out_f: int) -> nn.Linear:
    lin = nn.Linear(in_f, out_f)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def _logdet_pd(A: torch.Tensor) -> torch.Tensor:
    L = torch.linalg.cholesky(A)
    return 2.0 * torch.log(
        torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)


class ConeFusionFilter(nn.Module):
    """Wraps a v1 NGF as the factored prior; adds anchor + fusion gain
    (+ optional banded correction)."""

    def __init__(self, N: int, k: int, cfg: dict):
        super().__init__()
        self.N, self.k, self.cfg = N, k, cfg
        self.base = NGF(N, k, cfg)
        self.anchor = ConeAnchor(cfg)
        self.fuse_space = cfg["fuse_space"]
        if self.fuse_space not in ("linear", "log"):
            raise ValueError(f"unknown fuse_space {self.fuse_space!r}")
        H = cfg["gru_hidden"]
        bh = cfg["beta_hidden"]
        # beta features: [logdet(P) - logdet(A), log tr(P)/tr(A), gamma]
        self.beta_mlp = nn.Sequential(
            nn.Linear(H + 3, bh), nn.Tanh(), _zero_linear(bh, 1))
        lo, hi = cfg["beta_clamp"]
        self.beta_lo, self.beta_hi = float(lo), float(hi)
        self.fixed_beta = cfg.get("fixed_beta")   # ablation hook
        self.band = (ResidualCorrector(N, cfg)
                     if cfg.get("band_enabled") else None)
        if cfg.get("freeze_base"):
            for p in self.base.parameters():
                p.requires_grad_(False)

    # ── Fusion gain ──────────────────────────────────────────────────────
    def beta(self, h: torch.Tensor, P: torch.Tensor,
             A_recon: torch.Tensor) -> torch.Tensor:
        if self.fixed_beta is not None:
            return torch.full((h.shape[0], 1), float(self.fixed_beta),
                              dtype=h.dtype, device=h.device)
        feats = torch.stack([
            _logdet_pd(P) - _logdet_pd(A_recon),
            torch.log(torch.diagonal(P, dim1=-2, dim2=-1).sum(-1)
                      / torch.diagonal(A_recon, dim1=-2, dim2=-1).sum(-1)),
            self.anchor.gamma().expand(h.shape[0]).to(h.dtype),
        ], dim=-1)
        b = torch.sigmoid(self.beta_mlp(torch.cat([h, feats], dim=-1)))
        return b.clamp(self.beta_lo, self.beta_hi)

    # ── Cone fusion ──────────────────────────────────────────────────────
    def fuse(self, P: torch.Tensor, A_recon: torch.Tensor,
             b: torch.Tensor) -> torch.Tensor:
        b = b.view(-1, 1, 1)
        if self.fuse_space == "linear":
            return (1.0 - b) * P + b * A_recon
        return spd_expm((1.0 - b) * spd_logm(P) + b * spd_logm(A_recon))

    # ── One fused forecast from a predicted state and the anchor ─────────
    def forecast(self, pred: State, A: torch.Tensor, h: torch.Tensor,
                 E: torch.Tensor | None):
        P = reconstruct(pred)
        A_recon = self.anchor.reconstruct(A)
        b = self.beta(h, P, A_recon)
        Hf = self.fuse(P, A_recon, b)
        tau = None
        if self.band is not None and E is not None:
            if self.fuse_space == "linear":
                # lambda_min(H) >= (1-b) lambda_min(P) >= (1-b) min e^d
                lb = ((1.0 - b.squeeze(-1))
                      * factored_lam_min_lb(pred)).detach()
            else:
                lb = None                     # eigh fallback inside correct()
            Hf, tau = self.band.correct(Hf, E, lb)
        return Hf, b, tau

    # ── Training forward: fused one-step QLIKE + iterated horizons ───────
    def sequence_loss(self, obs_seq: list[State], x_seq: torch.Tensor,
                      Sigma_obs: torch.Tensor,
                      horizons: list[int] | None = None,
                      Sigma_future: torch.Tensor | None = None):
        """obs_seq: list of T observation States (batched (B, ...));
        Sigma_obs: (B, T, N, N) raw observations (for the anchor and the
        banded residual); Sigma_future: (B, max_h, N, N).

        Returns (loss, info). The base filter is teacher-forced exactly
        as in v1; the anchor and residual smoothers run on the raw
        observations in lockstep.
        """
        B = obs_seq[0].U.shape[0]
        dev, dt = obs_seq[0].U.device, obs_seq[0].U.dtype
        h = torch.zeros(B, self.cfg["gru_hidden"], device=dev, dtype=dt)
        prev, cur = obs_seq[0], obs_seq[1]
        A = self.anchor.init_state(Sigma_obs[:, 0])
        A = self.anchor.step(A, Sigma_obs[:, 1])
        E = (self.band.init_state(Sigma_obs[:, 0])
             if self.band is not None else None)
        if E is not None:
            E = self.band.step(E, Sigma_obs[:, 1], obs_seq[1])
        losses, betas = [], []
        T = len(obs_seq)
        for t in range(1, T - 1):
            phi = self.base.features(prev, cur, x_seq[:, t])
            h = self.base.gru(phi, h)
            pred = self.base.predict(cur, h)
            Hf, b, _ = self.forecast(pred, A, h, E)
            losses.append(qlike(Hf, Sigma_obs[:, t + 1]))
            betas.append(b)
            post, _ = self.base.update(pred, obs_seq[t + 1], h)
            A = self.anchor.step(A, Sigma_obs[:, t + 1])
            if E is not None:
                E = self.band.step(E, Sigma_obs[:, t + 1], obs_seq[t + 1])
            prev, cur = cur, post
        loss = torch.stack(losses, 1).mean()
        # iterated multi-horizon forecasts from the endpoint: the base
        # iterates its predict step; the anchor and residual are held
        # flat (martingale in the cone)
        if Sigma_future is not None and horizons:
            ph, pprev, pcur = h, prev, cur
            x_last = x_seq[:, T - 1]
            for step_i in range(1, max(horizons) + 1):
                pred, _, ph, _ = self.base.step(pprev, pcur, x_last, ph, None)
                pprev, pcur = pcur, pred
                if step_i in horizons:
                    Hf, _, _ = self.forecast(pred, A, ph, E)
                    loss = loss + qlike(
                        Hf, Sigma_future[:, step_i - 1]).mean() / len(horizons)
        info = {"mean_beta": torch.stack(betas).mean().item()}
        return loss, info


# ═══════════════════════════════════════════════════════════════════════════
# Full-series filtering for evaluation
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def filter_series_fused(model: ConeFusionFilter, Sigma_series: torch.Tensor,
                        exog: torch.Tensor, cfg: dict, horizons=(1, 5)):
    """Run the fused filter across an entire (T, N, N) series.

    Alignment matches v1's filter_series: one_step[i] is the forecast of
    block i + 2; iterated[h][t + h] is the h-step forecast issued at t.
    Also returns the base filter's subspace velocity and filtered U (the
    readouts are a function of the factored backbone, by design), the
    per-step fusion gains beta, and the band damping activation.
    """
    model.eval()
    T = Sigma_series.shape[0]
    k = model.k
    obs = [decompose(Sigma_series[t: t + 1], k, cfg["eig_floor"],
                     cfg["resid_floor"]) for t in range(T)]
    dev, dt = Sigma_series.device, Sigma_series.dtype
    h = torch.zeros(1, cfg["gru_hidden"], device=dev, dtype=dt)
    prev, cur = obs[0], obs[1]
    A = model.anchor.init_state(Sigma_series[0: 1])
    A = model.anchor.step(A, Sigma_series[1: 2])
    E = (model.band.init_state(Sigma_series[0: 1])
         if model.band is not None else None)
    if E is not None:
        E = model.band.step(E, Sigma_series[1: 2], obs[1])
    from ngf.geometry import grassmann_dist
    one_step, betas, taus, vel, U_filt = [], [], [], [], [cur.U[0]]
    iterated = {hz: {} for hz in horizons}
    for t in range(1, T - 1):
        phi = model.base.features(prev, cur, exog[t: t + 1])
        h = model.base.gru(phi, h)
        pred = model.base.predict(cur, h)
        Hf, b, tau = model.forecast(pred, A, h, E)
        one_step.append(Hf[0])
        betas.append(b[0, 0])
        if tau is not None:
            taus.append(tau[0])
        post, _ = model.base.update(pred, obs[t + 1], h)
        vel.append(grassmann_dist(cur.U, post.U)[0])
        # iterated forecasts issued at t: base iterates, anchor/residual flat
        ph, pprev, pcur = h, cur, post
        for step_i in range(1, max(horizons) + 1):
            p2, _, ph, _ = model.base.step(pprev, pcur, exog[t: t + 1],
                                           ph, None)
            pprev, pcur = pcur, p2
            if step_i in horizons and t + step_i <= T - 1:
                Hi, _, _ = model.forecast(p2, A, ph, E)
                iterated[step_i][t + step_i] = Hi[0]
        A = model.anchor.step(A, Sigma_series[t + 1: t + 2])
        if E is not None:
            E = model.band.step(E, Sigma_series[t + 1: t + 2], obs[t + 1])
        prev, cur = cur, post
        U_filt.append(post.U[0])
    return {
        "one_step": torch.stack(one_step),
        "betas": torch.stack(betas),
        "taus": torch.stack(taus) if taus else None,
        "velocity": torch.stack(vel),
        "U_filtered": torch.stack(U_filt),
        "iterated": iterated,
        "gamma": model.anchor.gamma().item(),
    }
