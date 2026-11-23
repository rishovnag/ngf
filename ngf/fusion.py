"""The fused filter (NGF-FC; Section 3.4 of the paper).

The factor-subspace filter keeps its rank-k factor model for the state,
and the forecast leaves that class: an exponential smoother with an
estimated rate,

    A_t = (1 - gamma) A_{t-1} + gamma Sigma_t,

runs alongside the filter, and the forecast is the convex combination

    H_{t+1|t} = (1 - beta_t) Sigma(s_{t+1|t}) + beta_t A_t,

positive definite because the cone is convex. The weight beta_t is the
output of a small network that reads the hidden state of the filter, the
difference of the log determinants and the log ratio of the traces of
the two components, and gamma. At h > 1 the filter is iterated and the
smoother is held fixed.

Limits (asserted in the tests): beta = 0 is the filter; beta = 1 with
gamma at its initial value 1 - 0.94 is the RiskMetrics EWMA. The output
layer of the weight network is initialized at zero, so that estimation
starts from beta = 1/2.

Two recipes: `freeze_base` holds an estimated filter fixed (loaded from
`base_checkpoint_dir`) and estimates gamma and the weight network only;
otherwise everything is estimated jointly. Estimation follows the recipe
of ngf.train in every respect.

On the deseasonalized covariance the smoother is a diurnal EWMA with an
estimated rate.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import NGF
from .state import State, decompose, qlike, reconstruct
from .train import DTYPE, _slice_state, prepare, splits


def _zero_linear(in_f: int, out_f: int) -> nn.Linear:
    lin = nn.Linear(in_f, out_f)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def _logdet_pd(A: torch.Tensor) -> torch.Tensor:
    L = torch.linalg.cholesky(A)
    return 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)


class Smoother(nn.Module):
    """Exponential smoother of the observed covariance with an estimated
    rate gamma = sigmoid(gamma_logit). Started at the first observation,
    as ngf.baselines.ewma_forecast is."""

    def __init__(self, cfg: dict):
        super().__init__()
        g0 = float(cfg["anchor_gamma_init"])
        self.gamma_logit = nn.Parameter(
            torch.tensor(math.log(g0 / (1.0 - g0)), dtype=torch.float64))

    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma_logit)

    def step(self, A: torch.Tensor, Sigma_obs: torch.Tensor) -> torch.Tensor:
        g = self.gamma().to(A.dtype)
        return (1.0 - g) * A + g * Sigma_obs


class FusedFilter(nn.Module):
    """The filter (`base`), the smoother (`anchor`) and the weight network
    (`beta_mlp`)."""

    def __init__(self, N: int, k: int, cfg: dict):
        super().__init__()
        self.N, self.k, self.cfg = N, k, cfg
        self.base = NGF(N, k, cfg)
        self.anchor = Smoother(cfg)
        H = cfg["gru_hidden"]
        bh = cfg["beta_hidden"]
        self.beta_mlp = nn.Sequential(
            nn.Linear(H + 3, bh), nn.Tanh(), _zero_linear(bh, 1))
        lo, hi = cfg["beta_clamp"]
        self.beta_lo, self.beta_hi = float(lo), float(hi)
        if cfg.get("freeze_base"):
            for p in self.base.parameters():
                p.requires_grad_(False)

    def beta(self, h: torch.Tensor, P: torch.Tensor,
             A: torch.Tensor) -> torch.Tensor:
        feats = torch.stack([
            _logdet_pd(P) - _logdet_pd(A),
            torch.log(torch.diagonal(P, dim1=-2, dim2=-1).sum(-1)
                      / torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)),
            self.anchor.gamma().expand(h.shape[0]).to(h.dtype),
        ], dim=-1)
        b = torch.sigmoid(self.beta_mlp(torch.cat([h, feats], dim=-1)))
        return b.clamp(self.beta_lo, self.beta_hi)

    def forecast(self, pred: State, A: torch.Tensor, h: torch.Tensor):
        """The fused forecast from a predicted state and the smoother."""
        P = reconstruct(pred)
        b = self.beta(h, P, A)
        w = b.view(-1, 1, 1)
        return (1.0 - w) * P + w * A, b

    def sequence_loss(self, obs_seq: list[State], x_seq: torch.Tensor,
                      Sigma_obs: torch.Tensor,
                      horizons: list[int] | None = None,
                      Sigma_future: torch.Tensor | None = None):
        """QLIKE of the fused one-step forecasts along a window plus that
        of the forecasts at `horizons` from its end.

        obs_seq: T observation States, batched (B, ...); Sigma_obs:
        (B, T, N, N); Sigma_future: (B, max_h, N, N). The filter is
        teacher-forced as in ngf.model, and the smoother runs on the
        observations in step with it.
        """
        B = obs_seq[0].U.shape[0]
        dev, dt = obs_seq[0].U.device, obs_seq[0].U.dtype
        h = torch.zeros(B, self.cfg["gru_hidden"], device=dev, dtype=dt)
        prev, cur = obs_seq[0], obs_seq[1]
        A = self.anchor.step(Sigma_obs[:, 0], Sigma_obs[:, 1])
        losses, betas = [], []
        T = len(obs_seq)
        for t in range(1, T - 1):
            phi = self.base.features(prev, cur, x_seq[:, t])
            h = self.base.gru(phi, h)
            pred = self.base.predict(cur, h)
            Hf, b = self.forecast(pred, A, h)
            losses.append(qlike(Hf, Sigma_obs[:, t + 1]))
            betas.append(b)
            post, _ = self.base.update(pred, obs_seq[t + 1], h)
            A = self.anchor.step(A, Sigma_obs[:, t + 1])
            prev, cur = cur, post
        loss = torch.stack(losses, 1).mean()
        # from the end of the window: the filter iterates its prediction
        # step and the smoother is held fixed
        if Sigma_future is not None and horizons:
            ph, pprev, pcur = h, prev, cur
            x_last = x_seq[:, T - 1]
            for step_i in range(1, max(horizons) + 1):
                pred, _, ph, _ = self.base.step(pprev, pcur, x_last, ph, None)
                pprev, pcur = pcur, pred
                if step_i in horizons:
                    Hf, _ = self.forecast(pred, A, ph)
                    loss = loss + qlike(
                        Hf, Sigma_future[:, step_i - 1]).mean() / len(horizons)
        return loss, {"mean_beta": torch.stack(betas).mean().item()}


@torch.no_grad()
def filter_series_fused(model: FusedFilter, Sigma_series: torch.Tensor,
                        exog: torch.Tensor, cfg: dict, horizons=(1, 5)):
    """Run the fused filter across an entire (T, N, N) series.

    Alignment as in ngf.model.filter_series: one_step[i] is the forecast
    of block i + 2, and iterated[h][t + h] is the h-step forecast issued
    at t, which uses observations through block t only. Also returns the
    weights beta of the one-step forecasts and the estimated gamma.
    """
    model.eval()
    T = Sigma_series.shape[0]
    obs = [decompose(Sigma_series[t: t + 1], model.k, cfg["eig_floor"],
                     cfg["resid_floor"]) for t in range(T)]
    dev, dt = Sigma_series.device, Sigma_series.dtype
    h = torch.zeros(1, cfg["gru_hidden"], device=dev, dtype=dt)
    prev, cur = obs[0], obs[1]
    A = model.anchor.step(Sigma_series[0: 1], Sigma_series[1: 2])
    one_step, betas = [], []
    iterated = {hz: {} for hz in horizons}
    for t in range(1, T - 1):
        phi = model.base.features(prev, cur, exog[t: t + 1])
        h = model.base.gru(phi, h)
        pred = model.base.predict(cur, h)
        Hf, b = model.forecast(pred, A, h)
        one_step.append(Hf[0])
        betas.append(b[0, 0])
        post, _ = model.base.update(pred, obs[t + 1], h)
        # forecasts issued at t: the smoother has absorbed block t, `pred`
        # is the first prediction step from the filtered state at t, and
        # the remaining h - 1 steps iterate from it
        if 1 in horizons:
            iterated[1][t + 1] = Hf[0]
        ph, pprev, pcur = h, cur, pred
        for step_i in range(2, max(horizons) + 1):
            p2, _, ph, _ = model.base.step(pprev, pcur, exog[t: t + 1],
                                           ph, None)
            pprev, pcur = pcur, p2
            if step_i in horizons and t + step_i <= T - 1:
                iterated[step_i][t + step_i] = model.forecast(p2, A, ph)[0][0]
        A = model.anchor.step(A, Sigma_series[t + 1: t + 2])
        prev, cur = cur, post
    return {"one_step": torch.stack(one_step),
            "betas": torch.stack(betas),
            "iterated": iterated,
            "gamma": model.anchor.gamma().item()}


# ═══════════════════════════════════════════════════════════════════════════
# Estimation
# ═══════════════════════════════════════════════════════════════════════════

def build_model(N: int, cfg: dict, seed: int) -> FusedFilter:
    """The fused filter, with the filter of `seed` loaded from
    cfg["base_checkpoint_dir"] when that is set."""
    model = FusedFilter(N, cfg["k"], cfg).to(DTYPE)
    ck_dir = cfg.get("base_checkpoint_dir")
    if ck_dir:
        model.base.load_state_dict(torch.load(
            Path(ck_dir) / f"ngf_seed{seed}.pth", map_location="cpu"))
    return model


def train_fusion(store: dict, cfg: dict, seed: int = 0, verbose: bool = True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Sig, exog = prepare(store, cfg)
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)
    all_obs = decompose(Sig, cfg["k"], cfg["eig_floor"], cfg["resid_floor"])

    model = build_model(N, cfg, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg["lr_plateau_factor"],
        patience=cfg["lr_plateau_patience"], min_lr=cfg["lr_min"])
    warmup = cfg["warmup_epochs"]
    L = cfg["seq_len"]
    max_h = max(cfg["horizons"])
    B = cfg["batch_size"]
    steps_per_epoch = max(1, (tr_end - L - max_h) // (B * L // 4))

    best_val, best_state, patience = np.inf, None, 0
    n_skipped = 0
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        if warmup and epoch < warmup:
            scale = (epoch + 1) / warmup
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * scale
        ep_loss, ep_beta = 0.0, 0.0
        for _ in range(steps_per_epoch):
            starts = np.random.randint(0, tr_end - L - max_h, size=B)
            idx = torch.as_tensor(starts)
            obs_seq = [_slice_state(all_obs, idx + t) for t in range(L)]
            x_seq = torch.stack([exog[idx + t] for t in range(L)], dim=1)
            Sigma_obs = torch.stack([Sig[idx + t] for t in range(L)], dim=1)
            Sigma_fut = torch.stack(
                [Sig[idx + L - 1 + h] for h in range(1, max_h + 1)], dim=1)
            loss, info = model.sequence_loss(obs_seq, x_seq, Sigma_obs,
                                             cfg["horizons"], Sigma_fut)
            if not torch.isfinite(loss):
                n_skipped += 1
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip_norm"])
            opt.step()
            ep_loss += loss.item()
            ep_beta += info["mean_beta"]
        ep_loss /= steps_per_epoch
        ep_beta /= steps_per_epoch

        val = _region_qlike_fused(model, Sig, exog, cfg, tr_end, va_end)
        if epoch >= warmup:
            plateau.step(val)
        lr_now = opt.param_groups[0]["lr"]
        gamma = model.anchor.gamma().item()
        history.append({"epoch": epoch, "train_loss": ep_loss,
                        "val_qlike": val, "lr": lr_now,
                        "mean_beta": ep_beta, "gamma": gamma,
                        "skipped_batches": n_skipped})
        if verbose:
            print(f"  epoch {epoch:03d} | train {ep_loss:.4f} | "
                  f"val QLIKE {val:.4f} | beta {ep_beta:.3f} | "
                  f"gamma {gamma:.4f} | lr {lr_now:.1e}")
        if val < best_val - 1e-5:
            best_val, patience = val, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience += 1
            if patience >= cfg["early_stopping_patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_val_qlike": best_val,
                   "seed": seed}


@torch.no_grad()
def _region_qlike_fused(model, Sig, exog, cfg, lo, hi) -> float:
    res = filter_series_fused(model, Sig[: hi], exog[: hi], cfg,
                              horizons=(1,))
    fc = res["one_step"]                       # forecasts of blocks 2..hi-1
    tgt_idx = np.arange(2, hi)
    m = (tgt_idx >= lo) & (tgt_idx < hi)
    H = fc[m]
    S = Sig[tgt_idx[m]]
    vals = []
    for i in range(len(H)):
        try:
            vals.append(qlike(H[i: i + 1], S[i: i + 1]).item())
        except Exception:
            pass
    return float(np.mean(vals)) if vals else np.inf


@torch.no_grad()
def fusion_forecasts(model, store: dict, cfg: dict):
    """Forecasts of the whole series in the shared alignment
    ({h: (T, N, N)}, entry t = forecast of block t issued at t - h), and
    the output of filter_series_fused."""
    Sig, exog = prepare(store, cfg)
    T, N, _ = Sig.shape
    res = filter_series_fused(model, Sig, exog, cfg,
                              horizons=tuple(cfg["horizons"]))
    out = {h: np.full((T, N, N), np.nan) for h in cfg["horizons"]}
    one = res["one_step"].numpy()
    for i in range(one.shape[0]):
        out[1][i + 2] = one[i]
    for h in cfg["horizons"]:
        if h == 1:
            continue
        for tt, M in res["iterated"][h].items():
            out[h][tt] = M.numpy()
    return out, res
