"""The Neural Geodesic Filter (NGF).

A recurrent state-space model whose latent state lives on
Gr(N, k) x R^k x R^N (factor subspace, log eigenvalues, log idiosyncratic
variances).

Predict step: a GRU consumes gauge-invariant trajectory features and emits
  (i) a raw ambient matrix W_t projected to the horizontal space at U_t and
      retracted by the Grassmann exponential map -> U_{t+1|t},
  (ii) additive drifts for lambda and d in log space.
Update step: the observation is decomposed by Pi (detached), gauge-aligned
by orthogonal Procrustes, and fused along the connecting geodesic with a
learned gain alpha in (0,1)^3 emitted by a gain network reading the hidden
state and the innovation magnitudes.

Zero-initialized heads and gain-logit make the *untrained* filter a
geodesic random walk / observation interpolation with alpha = 1/2 — the
stability prior of Sec. IV-E.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .geometry import (grassmann_dist, grassmann_exp, grassmann_log,
                       horizontal_project, principal_angles, procrustes_align)
from .state import State, decompose, qlike, reconstruct


def _zero_linear(in_f: int, out_f: int) -> nn.Linear:
    lin = nn.Linear(in_f, out_f)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


class NGF(nn.Module):
    def __init__(self, N: int, k: int, cfg: dict):
        super().__init__()
        self.N, self.k = N, k
        self.cfg = cfg
        H = cfg["gru_hidden"]
        n_exog = cfg["n_exog"]
        # phi_t = [theta (k), cos theta (k), ||theta|| (1),
        #          dlam (k), dd (N), lam (k), d (N), x (n_exog)]
        self.feat_dim = 4 * k + 2 * N + 1 + n_exog
        # Input normalization (recipe v2): the raw features mix scales
        # (angles ~1e-2, log-eigenvalues ~-10); LayerNorm conditions the
        # GRU input without touching the state-space geometry.
        self.feat_norm = (nn.LayerNorm(self.feat_dim)
                          if cfg.get("feature_norm", True) else nn.Identity())
        self.gru = nn.GRUCell(self.feat_dim, H)
        self.head_W = _zero_linear(H, N * k)
        self.head_dlam = _zero_linear(H, k)
        self.head_dd = _zero_linear(H, N)
        gh = cfg["gain_hidden"]
        self.gain_mlp = nn.Sequential(
            nn.Linear(H + 3, gh), nn.Tanh(), _zero_linear(gh, 3))
        lo, hi = cfg["gain_clamp"]
        self.gain_lo, self.gain_hi = float(lo), float(hi)
        self.fixed_gain = cfg.get("fixed_gain")

    # ── Gauge-invariant trajectory features (Eq. 6) ──────────────────────
    def features(self, prev: State, cur: State, x: torch.Tensor) -> torch.Tensor:
        th = principal_angles(prev.U, cur.U)                     # (B, k)
        phi = torch.cat([
            th, torch.cos(th), th.norm(dim=-1, keepdim=True),
            cur.lam - prev.lam, cur.d - prev.d, cur.lam, cur.d, x,
        ], dim=-1)
        return self.feat_norm(phi)

    # ── Predict (Eqs. 7-8) ───────────────────────────────────────────────
    def predict(self, cur: State, h: torch.Tensor) -> State:
        B = h.shape[0]
        W = self.head_W(h).view(B, self.N, self.k)
        Delta = horizontal_project(cur.U, W)
        U_pred = grassmann_exp(cur.U, Delta)
        return State(U=U_pred,
                     lam=cur.lam + self.head_dlam(h),
                     d=cur.d + self.head_dd(h))

    # ── Update (Eqs. 9-11) ───────────────────────────────────────────────
    def update(self, pred: State, obs: State, h: torch.Tensor) -> tuple[State, torch.Tensor]:
        U_obs = procrustes_align(obs.U, pred.U)                  # gauge fix
        iota = torch.stack([
            grassmann_dist(pred.U, U_obs),
            (obs.lam - pred.lam).abs().mean(-1),
            (obs.d - pred.d).abs().mean(-1),
        ], dim=-1)                                               # (B, 3)
        if self.fixed_gain is not None:
            alpha = torch.full_like(iota, float(self.fixed_gain))
        else:
            alpha = torch.sigmoid(self.gain_mlp(torch.cat([h, iota], -1)))
            alpha = alpha.clamp(self.gain_lo, self.gain_hi)
        aU = alpha[:, 0].view(-1, 1, 1)
        Delta = grassmann_log(pred.U, U_obs)
        U_post = grassmann_exp(pred.U, aU * Delta)
        lam_post = (1 - alpha[:, 1:2]) * pred.lam + alpha[:, 1:2] * obs.lam
        d_post = (1 - alpha[:, 2:3]) * pred.d + alpha[:, 2:3] * obs.d
        return State(U=U_post, lam=lam_post, d=d_post), alpha

    # ── One filter step ──────────────────────────────────────────────────
    def step(self, prev: State, cur: State, x: torch.Tensor,
             h: torch.Tensor, obs_next: State | None):
        phi = self.features(prev, cur, x)
        h = self.gru(phi, h)
        pred = self.predict(cur, h)
        if obs_next is None:
            return pred, None, h, None
        post, alpha = self.update(pred, obs_next, h)
        return pred, post, h, alpha

    # ── Filter a batch of sequences (teacher-forced on observations) ─────
    def forward(self, obs_seq: list[State], x_seq: torch.Tensor,
                horizons: list[int] | None = None,
                obs_future: list[State] | None = None):
        """obs_seq: list of T observation States, each batched (B, ...);
        x_seq: (B, T, n_exog). Returns mean one-step QLIKE-ready forecasts.

        Output: dict with 'forecasts' (list of predicted States for
        t = 2..T-1 aligned to obs t), 'gains', and iterated multi-horizon
        forecasts from the endpoint if `horizons` is given.
        """
        B = obs_seq[0].U.shape[0]
        dev = obs_seq[0].U.device
        h = torch.zeros(B, self.cfg["gru_hidden"], device=dev,
                        dtype=obs_seq[0].U.dtype)
        prev, cur = obs_seq[0], obs_seq[1]
        forecasts, gains = [], []
        for t in range(1, len(obs_seq) - 1):
            pred, post, h, alpha = self.step(prev, cur, x_seq[:, t], h,
                                             obs_seq[t + 1])
            forecasts.append(pred)          # forecast of block t+1
            gains.append(alpha)
            prev, cur = cur, post
        out = {"forecasts": forecasts, "gains": gains,
               "last_state": cur, "last_prev": prev, "h": h}
        if horizons:
            iter_fc = {}
            ph, pprev, pcur = h, prev, cur
            x_last = x_seq[:, len(obs_seq) - 1]
            for step_i in range(1, max(horizons) + 1):
                pred, _, ph, _ = self.step(pprev, pcur, x_last, ph, None)
                pprev, pcur = pcur, pred
                if step_i in horizons:
                    iter_fc[step_i] = pred
            out["iterated"] = iter_fc
        return out


# ═══════════════════════════════════════════════════════════════════════════
# Losses over a filtered sequence (Eq. 12)
# ═══════════════════════════════════════════════════════════════════════════

def sequence_loss(model: NGF, obs_seq, x_seq, Sigma_obs, horizons,
                  Sigma_future=None):
    """QLIKE of one-step-ahead filtered forecasts along the sequence plus
    the same loss on iterated multi-horizon forecasts from the endpoint.

    obs_seq: list of T States (B, ...); Sigma_obs: (B, T, N, N);
    Sigma_future: (B, max_h, N, N) observations beyond the endpoint.
    """
    out = model(obs_seq, x_seq, horizons=horizons if Sigma_future is not None else None)
    losses = []
    for t, pred in enumerate(out["forecasts"], start=2):
        H = reconstruct(pred)
        losses.append(qlike(H, Sigma_obs[:, t]))
    loss = torch.stack(losses, 1).mean()
    if Sigma_future is not None and horizons:
        for hz in horizons:
            H = reconstruct(out["iterated"][hz])
            loss = loss + qlike(H, Sigma_future[:, hz - 1]).mean() / len(horizons)
    return loss, out


# ═══════════════════════════════════════════════════════════════════════════
# Full-series filtering for evaluation
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def filter_series(model: NGF, Sigma_series: torch.Tensor, exog: torch.Tensor,
                  cfg: dict, horizons=(1, 5)):
    """Run the filter across an entire (T, N, N) series. Returns one-step
    forecasts (T-2, N, N) aligned to observations t = 2..T-1, gains,
    filtered states, geodesic subspace velocity, projection-residual
    inputs, and iterated h-step forecasts issued at every t.
    """
    model.eval()
    T = Sigma_series.shape[0]
    k = model.k
    obs = [decompose(Sigma_series[t: t + 1], k, cfg["eig_floor"],
                     cfg["resid_floor"]) for t in range(T)]
    dev = Sigma_series.device
    h = torch.zeros(1, cfg["gru_hidden"], device=dev, dtype=Sigma_series.dtype)
    prev, cur = obs[0], obs[1]
    one_step, gains, vel, U_filt = [], [], [], [cur.U[0]]
    iterated = {hz: {} for hz in horizons}
    for t in range(1, T - 1):
        pred, post, h, alpha = model.step(prev, cur, exog[t: t + 1], h,
                                          obs[t + 1])
        one_step.append(reconstruct(pred)[0])
        gains.append(alpha[0])
        vel.append(grassmann_dist(cur.U, post.U)[0])
        # iterated forecasts issued at time t (predict t+1 .. t+max_h)
        ph, pprev, pcur = h, cur, post
        for step_i in range(1, max(horizons) + 1):
            p2, _, ph, _ = model.step(pprev, pcur, exog[t: t + 1], ph, None)
            pprev, pcur = pcur, p2
            if step_i in horizons and t + step_i <= T - 1:
                iterated[step_i][t + step_i] = reconstruct(p2)[0]
        prev, cur = cur, post
        U_filt.append(post.U[0])
    return {
        "one_step": torch.stack(one_step),          # forecast of t=2..T-1
        "gains": torch.stack(gains),
        "velocity": torch.stack(vel),
        "U_filtered": torch.stack(U_filt),
        "iterated": iterated,
    }
