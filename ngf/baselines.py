"""Benchmark forecasters (Section 3.5 of the paper).

Smoothers
    EWMA (RiskMetrics) and the diurnal EWMA: the EWMA of the
    deseasonalized covariance, rescaled by the level factor of the target
    block.
Without an estimated network
    DCC-GARCH: scalar DCC(1,1) with GARCH(1,1) margins on block returns.
    DCC-NL: the same with the analytical nonlinear shrinkage of the
        correlation target (Engle, Ledoit and Wolf 2019).
    Cholesky-HAR: a heterogeneous autoregression on the Cholesky factors
        (after Chiriac and Voev 2011). The stores key this model as
        "HAR-DRD", the name in use when they were written;
        ngf.labels.display maps the key to the name shown. It is not the
        variance-correlation HAR-DRD of Oh and Patton.
    Ledoit-Wolf: linear shrinkage of the trailing mean.
    Geodesic random walk: the filter's state space without estimation.
    GROUSE, PETRELS: subspace trackers embedded in the filter's state,
        with the tracked subspace and EWMA-smoothed magnitudes.
Estimated, on the filter's recipe (ngf.train)
    Euclidean vech-GRU: the unconstrained control, matched to the filter
        in its parameter count and inputs.
    SPD-SRU: a recurrent network on the SPD manifold.

Every forecaster returns {horizon: (T, N, N)}, where entry t is the
forecast of block t issued at t - horizon (NaN where no forecast exists),
so that all models share one alignment.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

from .data import phase_factors

from .geometry import grassmann_exp, grassmann_log
from .state import State, decompose, reconstruct


def _empty(T, N, horizons):
    return {h: np.full((T, N, N), np.nan) for h in horizons}


# ═══════════════════════════════════════════════════════════════════════════
# EWMA and the diurnal EWMA
# ═══════════════════════════════════════════════════════════════════════════

def ewma_forecast(Sigmas: np.ndarray, lam: float = 0.94,
                  horizons=(1, 5)) -> dict:
    T, N, _ = Sigmas.shape
    out = _empty(T, N, horizons)
    S = Sigmas[0].copy()
    for t in range(T - 1):
        S = lam * S + (1 - lam) * Sigmas[t]
        for h in horizons:                      # flat term structure
            if t + h < T:
                out[h][t + h] = S
    return out


def diurnal_ewma_forecast(Sigmas: np.ndarray, block_id: np.ndarray,
                          fit_end: int, val_end: int, horizons=(1, 5),
                          lam_grid=(0.90, 0.92, 0.94, 0.95, 0.96, 0.97),
                          n_phase: int = 5) -> tuple[dict, dict]:
    """Diurnally adjusted EWMA. The phase factors s_b come from the
    training region; EWMA runs on Sigma_t / s_{b(t)} and the forecast of
    block t is rescaled by s_{b(t)}, the factor of the target block. The
    forgetting factor is selected per horizon on the validation region
    [fit_end, val_end) by mean QLIKE. Returns (forecasts, info) with
    info = {"lambda": {h: lam}, "val_qlike": {h: v}, "phase_factors": s_b}.
    Nothing here uses the test region."""
    from .evaluation import qlike_series
    T, N, _ = Sigmas.shape
    s_b = phase_factors(Sigmas, block_id, fit_end, n_phase)
    fac = s_b[block_id][:, None, None]
    val_idx = np.arange(fit_end, val_end)
    out, lam_sel, val_sel = {}, {}, {}
    for h in horizons:
        best = None
        for lam in lam_grid:
            F = ewma_forecast(Sigmas / fac, lam, (h,))[h] * fac
            v = float(np.nanmean(qlike_series(F, Sigmas, val_idx)))
            if best is None or v < best[0]:
                best = (v, lam, F)
        val_sel[h], lam_sel[h], out[h] = best
    return out, {"lambda": lam_sel, "val_qlike": val_sel,
                 "phase_factors": s_b}


# ═══════════════════════════════════════════════════════════════════════════
# DCC-GARCH and DCC-NL: scalar DCC(1,1) with GARCH(1,1) margins on block returns
# ═══════════════════════════════════════════════════════════════════════════

def _garch11_fit(r: np.ndarray):
    """MLE for GARCH(1,1) with variance targeting. Returns (omega, a, b)."""
    v = r.var()

    def nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        om = v * (1 - a - b)
        s2, ll = v, 0.0
        for x in r:
            ll += 0.5 * (np.log(s2) + x * x / s2)
            s2 = om + a * x * x + b * s2
        return ll

    res = minimize(nll, x0=np.array([0.05, 0.90]), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 500})
    a, b = np.clip(res.x, 0.0, 0.998)
    if a + b >= 0.999:
        a, b = 0.05, 0.90
    return v * (1 - a - b), a, b


def _garch11_sigma2(r, om, a, b):
    s2 = np.empty(len(r) + 1)
    s2[0] = r.var()
    for t, x in enumerate(r):
        s2[t + 1] = om + a * x * x + b * s2[t]
    return s2


def dcc_forecast(returns: np.ndarray, fit_end: int, horizons=(1, 5),
                 corr_target: str = "sample") -> dict:
    """Scalar DCC(1,1)-GARCH(1,1). Parameters fit on returns[:fit_end]
    (train+val); recursions run through the whole series. Multi-horizon
    forecasts iterate the GARCH variances and hold R_{t+1} (standard
    approximation).

    corr_target: "sample" (classic DCC) or "nl" (DCC-NL: the
    unconditional correlation target is the Ledoit-Wolf 2020 analytical
    nonlinear shrinkage of the devolatilized residual covariance,
    Engle-Ledoit-Wolf 2019). The target is estimated on the fit region
    only, like every other DCC parameter."""
    T, N = returns.shape
    r = returns - returns[:fit_end].mean(0)
    params = [_garch11_fit(r[:fit_end, i]) for i in range(N)]
    sig2 = np.stack([_garch11_sigma2(r[:, i], *params[i]) for i in range(N)], 1)
    eps = r / np.sqrt(sig2[:-1])
    if corr_target == "nl":
        Snl = analytical_nonlinear_shrinkage(eps[:fit_end])
        dq = np.sqrt(np.diag(Snl))
        Sbar = Snl / np.outer(dq, dq)
    else:
        Sbar = np.corrcoef(eps[:fit_end].T)

    def dcc_nll(p):
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        Q = Sbar.copy()
        ll = 0.0
        for t in range(1, fit_end):
            Q = (1 - a - b) * Sbar + a * np.outer(eps[t - 1], eps[t - 1]) + b * Q
            dq = np.sqrt(np.diag(Q))
            R = Q / np.outer(dq, dq)
            sign, ld = np.linalg.slogdet(R)
            if sign <= 0:
                return 1e10
            e = eps[t]
            ll += 0.5 * (ld + e @ np.linalg.solve(R, e) - e @ e)
        return ll

    res = minimize(dcc_nll, x0=np.array([0.02, 0.95]), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 200})
    a, b = np.clip(res.x, 0.0, 0.998)
    if a + b >= 0.999:
        a, b = 0.02, 0.95

    out = _empty(T, N, horizons)
    Q = Sbar.copy()
    for t in range(1, T):
        Q = (1 - a - b) * Sbar + a * np.outer(eps[t - 1], eps[t - 1]) + b * Q
        dq = np.sqrt(np.diag(Q))
        R = Q / np.outer(dq, dq)
        # forecasts issued at t for t+h
        for h in horizons:
            if t + h >= T:
                continue
            s2f = np.empty(N)
            for i in range(N):
                om, ai, bi = params[i]
                s2 = sig2[t + 1, i]
                for _ in range(h - 1):
                    s2 = om + (ai + bi) * s2
                s2f[i] = s2
            D = np.sqrt(s2f)
            out[h][t + h] = np.outer(D, D) * R
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Cholesky-HAR (key "HAR-DRD" in the stores)
# ═══════════════════════════════════════════════════════════════════════════

def har_drd_forecast(Sigmas: np.ndarray, fit_end: int,
                     lags=(1, 5, 25), horizons=(1, 5)) -> dict:
    """HAR on vech of Cholesky factors (Chiriac-Voev). Per-element OLS,
    direct projection at each horizon; PSD reconstruction H = P P^T."""
    T, N, _ = Sigmas.shape
    tril = np.tril_indices(N)
    X = np.empty((T, len(tril[0])))
    for t in range(T):
        try:
            P = np.linalg.cholesky(Sigmas[t])
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(Sigmas[t])
            P = np.linalg.cholesky((V * np.maximum(w, 1e-12)) @ V.T)
        X[t] = P[tril]
    Lmax = max(lags)

    feats = np.empty((T, len(lags), X.shape[1]))
    for j, L in enumerate(lags):
        c = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), X]), axis=0)
        feats[:, j] = np.nan
        feats[L - 1:, j] = (c[L:] - c[:-L]) / L      # mean of last L rows
    out = _empty(T, N, horizons)
    for h in horizons:
        idx = np.arange(Lmax - 1, fit_end - h)
        coefs = np.empty((X.shape[1], 1 + len(lags)))
        for e in range(X.shape[1]):
            Ae = np.column_stack([np.ones(len(idx)),
                                  *[feats[idx, j, e] for j in range(len(lags))]])
            ye = X[idx + h, e]
            coefs[e] = np.linalg.lstsq(Ae, ye, rcond=None)[0]
        for t in range(Lmax - 1, T - h):
            pv = np.empty(X.shape[1])
            for e in range(X.shape[1]):
                ze = np.concatenate([[1.0], feats[t, :, e]])
                pv[e] = coefs[e] @ ze
            P = np.zeros((N, N))
            P[tril] = pv
            np.fill_diagonal(P, np.maximum(np.diag(P), 1e-8))
            out[h][t + h] = P @ P.T
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Ledoit-Wolf shrinkage of the trailing mean
# ═══════════════════════════════════════════════════════════════════════════

def ledoit_wolf_forecast(Sigmas: np.ndarray, window: int = 125,
                         horizons=(1, 5)) -> dict:
    """Shrink the trailing-window mean RCOV toward mu*I with the
    Ledoit-Wolf intensity computed over the window of realized matrices."""
    T, N, _ = Sigmas.shape
    out = _empty(T, N, horizons)
    for t in range(window, T):
        S = Sigmas[t - window: t]
        M = S.mean(0)
        mu = np.trace(M) / N
        F = mu * np.eye(N)
        beta2 = np.mean([np.sum((s - M) ** 2) for s in S]) / window
        delta2 = np.sum((M - F) ** 2)
        rho = min(1.0, beta2 / max(delta2, 1e-300))
        H = rho * F + (1 - rho) * M
        for h in horizons:
            if t + h - 1 < T:
                out[h][t + h - 1] = H
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Geodesic random walk: the state space without estimation
# ═══════════════════════════════════════════════════════════════════════════

def geodesic_rw_forecast(Sigmas: np.ndarray, k: int, rho: float = 0.5,
                         horizons=(1, 5)) -> dict:
    """Random walk in state coordinates with a damped geodesic drift: the
    subspace is extrapolated along the geodesic from the previous to the
    current state, and lambda and d linearly, by the factor
    rho (1 - rho^h) / (1 - rho), which stays bounded in h."""
    T, N, _ = Sigmas.shape
    St = torch.as_tensor(Sigmas, dtype=torch.float64)
    out = _empty(T, N, horizons)
    prev = decompose(St[0:1], k)
    for t in range(1, T):
        cur = decompose(St[t: t + 1], k)
        for h in horizons:
            if t + h >= T:
                continue
            fac = rho * (1 - rho ** h) / (1 - rho)
            back = grassmann_log(cur.U, prev.U)
            U_fc = grassmann_exp(cur.U, -fac * back)
            lam_fc = cur.lam + fac * (cur.lam - prev.lam)
            d_fc = cur.d + fac * (cur.d - prev.d)
            out[h][t + h] = reconstruct(State(U_fc, lam_fc, d_fc))[0].numpy()
        prev = cur
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Euclidean vech-GRU: the unconstrained control
#
# Coordinates: the half-vectorized Cholesky factor with the diagonal in
# logarithms. The map is a bijection to R^D and the reconstruction P P^T is
# positive definite for every output, so the control is trained on the same
# QLIKE loss as the filter.
# ═══════════════════════════════════════════════════════════════════════════

class VechGRU(nn.Module):
    def __init__(self, N: int, hidden: int, n_exog: int = 0):
        super().__init__()
        self.N = N
        self.D = N * (N + 1) // 2
        self.n_exog = n_exog
        self.gru = nn.GRU(self.D + n_exog, hidden, batch_first=True)
        self.head = nn.Linear(hidden, self.D)

    def forward(self, x, h0=None):
        y, hT = self.gru(x, h0)
        return self.head(y), hT


def _logchol_np(Sigmas: np.ndarray) -> np.ndarray:
    """Sigma -> vech of Cholesky factor with log diagonal, (T, D)."""
    T, N, _ = Sigmas.shape
    i, j = np.tril_indices(N)
    out = np.empty((T, len(i)))
    for t in range(T):
        try:
            P = np.linalg.cholesky(Sigmas[t])
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(Sigmas[t])
            P = np.linalg.cholesky((V * np.maximum(w, 1e-12)) @ V.T)
        v = P[i, j].copy()
        diag_pos = np.where(i == j)[0]
        v[diag_pos] = np.log(np.maximum(v[diag_pos], 1e-150))
        out[t] = v
    return out


def _logchol_reconstruct_torch(z: torch.Tensor, N: int) -> torch.Tensor:
    """(..., D) log-Cholesky coords -> (..., N, N) PD matrix P P^T.
    Differentiable; PD for every input."""
    i, j = np.tril_indices(N)
    diag_mask = torch.as_tensor(i == j, device=z.device)
    v = torch.where(diag_mask, torch.exp(z.clamp(max=30.0)), z)
    P = z.new_zeros(z.shape[:-1] + (N, N))
    P[..., list(i), list(j)] = v
    return P @ P.transpose(-2, -1)


def match_hidden_size(N: int, k: int, cfg: dict, n_exog: int = 0) -> int:
    """Pick the vech-GRU hidden size that parameter-matches NGF.
    n_exog is the number of exogenous inputs appended to the vech."""
    from .model import NGF
    target = sum(p.numel() for p in NGF(N, k, cfg).parameters())
    best, best_err = 8, float("inf")
    D = N * (N + 1) // 2
    for Hh in range(8, 512):
        n = 3 * ((D + n_exog) * Hh + Hh * Hh + 2 * Hh) + (Hh * D + D)
        err = abs(n - target)
        if err < best_err:
            best, best_err = Hh, err
    return best


def _standardize_exog(exog: np.ndarray, fit_end: int) -> np.ndarray:
    """Training-region standardization, identical to ngf.train.prepare."""
    exog = np.asarray(exog, dtype=np.float64)
    mu = exog[:fit_end].mean(0)
    sd = exog[:fit_end].std(0, ddof=1) + 1e-12
    return (exog - mu) / sd


def vech_gru_forecast(Sigmas: np.ndarray, fit_end: int, val_end: int,
                      cfg: dict, k: int, seed: int = 0, horizons=(1, 5),
                      exog: np.ndarray | None = None) -> dict:
    """The unconstrained control: a GRU on the half-vectorized Cholesky
    factor with the diagonal in logarithms (positive definite by
    parameterization), with the exogenous features x_t appended to its
    input and a hidden size that matches the parameter count of the
    filter. The training history of the last call is left in
    vech_gru_forecast.last_history.

    Mirrors ngf.train.train_ngf step for step: windows of cfg['seq_len']
    blocks, cfg['batch_size'] windows per update,
    (fit_end - L - max_h) // (B * L // 4) updates per epoch, linear LR
    warmup then ReduceLROnPlateau on validation QLIKE, gradient clipping,
    early stopping counted in epochs, and the loss of
    ngf.model.sequence_loss: mean one-step QLIKE along the window plus the
    iterated endpoint terms at every training horizon. Iterated steps
    feed the network its own prediction with x held at its value at the
    issue block, as the filter does."""
    from .state import qlike as qlike_t
    torch.manual_seed(seed)
    np.random.seed(seed)
    T, N, _ = Sigmas.shape
    Z_np = _logchol_np(Sigmas)
    mu, sd = Z_np[:fit_end].mean(0), Z_np[:fit_end].std(0) + 1e-12
    Zt = torch.as_tensor((Z_np - mu) / sd, dtype=torch.float64)
    mu_t = torch.as_tensor(mu); sd_t = torch.as_tensor(sd)
    Sig_t = torch.as_tensor(Sigmas, dtype=torch.float64)
    if exog is not None:
        X = torch.as_tensor(_standardize_exog(exog, fit_end),
                            dtype=torch.float64)
    else:
        X = Zt.new_zeros((T, 0))
    n_x = X.shape[1]
    inp = torch.cat([Zt, X], dim=-1)                    # (T, D + n_x)
    hidden = match_hidden_size(N, k, cfg, n_exog=n_x)
    net = VechGRU(N, hidden, n_exog=n_x).double()
    lr0 = cfg.get("lr", 3e-4)
    opt = torch.optim.Adam(net.parameters(), lr=lr0,
                           weight_decay=cfg.get("weight_decay", 1e-5))
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg.get("lr_plateau_factor", 0.5),
        patience=cfg.get("lr_plateau_patience", 4),
        min_lr=cfg.get("lr_min", 1e-5))
    warmup = cfg.get("warmup_epochs", 0)
    L = min(cfg.get("seq_len", 64), max(8, fit_end // 4))
    B = cfg.get("batch_size", 16)
    hz_train = tuple(cfg.get("horizons", horizons))
    max_h = max(hz_train)
    steps_per_epoch = max(1, (fit_end - L - max_h) // (B * L // 4))

    def _recon(z):
        return _logchol_reconstruct_torch(z * sd_t + mu_t, N)

    def _iterate(z, hcur, x_hold, n_steps):
        """Yield (step, z_step): z is the prediction `step` blocks past
        the issue block; later steps feed the prediction back in."""
        for step_i in range(1, n_steps + 1):
            yield step_i, z
            if step_i < n_steps:
                y2, hcur = net.gru(torch.cat([z, x_hold], -1).unsqueeze(1),
                                   hcur)
                z = net.head(y2[:, 0])

    best_val, best_state, patience = np.inf, None, 0
    history = []
    for epoch in range(cfg.get("epochs", 80)):
        net.train()
        if warmup and epoch < warmup:
            for g in opt.param_groups:
                g["lr"] = lr0 * (epoch + 1) / warmup
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            starts = np.random.randint(0, fit_end - L - max_h, size=B)
            idx = torch.as_tensor(starts)
            win = torch.stack([inp[s: s + L] for s in starts])   # (B, L, .)
            y, hT = net(win)            # y[:, i] predicts block start+i+1
            targ = torch.stack([Sig_t[s + 1: s + L] for s in starts])
            loss = qlike_t(_recon(y[:, :-1]), targ).mean()
            for step_i, z in _iterate(y[:, -1], hT, X[idx + L - 1], max_h):
                if step_i in hz_train:
                    loss = loss + qlike_t(
                        _recon(z), Sig_t[idx + L - 1 + step_i]
                    ).mean() / len(hz_train)
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),
                                           cfg.get("grad_clip_norm", 1.0))
            opt.step()
            ep_loss += loss.item()
        net.eval()
        with torch.no_grad():
            pv, _ = net(inp[:val_end - 1].unsqueeze(0))
            vl = qlike_t(_recon(pv[0, fit_end - 1:]),
                         Sig_t[fit_end: val_end]).mean().item()
        if epoch >= warmup:
            plateau.step(vl)
        history.append({"epoch": epoch,
                        "train_loss": ep_loss / steps_per_epoch,
                        "val_qlike": vl, "lr": opt.param_groups[0]["lr"]})
        if vl < best_val - 1e-5:
            best_val, patience = vl, 0
            best_state = {kk: v.clone() for kk, v in net.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.get("early_stopping_patience", 15):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    out = _empty(T, N, horizons)
    with torch.no_grad():
        Hs, _ = net.gru(inp.unsqueeze(0))           # (1, T, hidden)
        z1 = net.head(Hs[0])     # z1[i]: forecast of block i+1 issued at i
        for step_i, z in _iterate(z1, Hs, X, max(horizons)):
            if step_i in horizons and step_i < T:
                out[step_i][step_i:] = _recon(z).numpy()[: T - step_i]
    vech_gru_forecast.last_history = history       # for the run log
    return out


# ═══════════════════════════════════════════════════════════════════════════
# SPD-SRU (Chakraborty et al. 2018): a recurrent model whose hidden state is
# a bank of SPD matrices. Congruence transforms of the observed covariance,
# weighted Frechet means at several memory lengths in the Log-Euclidean
# metric (convex combinations in log space), and a congruence output map.
# Every intermediate quantity and every forecast is positive definite.
# ═══════════════════════════════════════════════════════════════════════════

def _logm_sym(A: torch.Tensor) -> torch.Tensor:
    w, V = torch.linalg.eigh(0.5 * (A + A.transpose(-2, -1)))
    return (V * torch.log(w.clamp_min(1e-14)).unsqueeze(-2)) \
        @ V.transpose(-2, -1)


def _expm_sym(A: torch.Tensor) -> torch.Tensor:
    w, V = torch.linalg.eigh(0.5 * (A + A.transpose(-2, -1)))
    return (V * torch.exp(w.clamp(-60, 60)).unsqueeze(-2)) \
        @ V.transpose(-2, -1)


class SPDSRU(nn.Module):
    """SPD statistical recurrent unit (LE metric), full-matrix state.

    Per step, with observation Sigma_t:
        X^c   = W_1^c Sigma_t W_1^cT + ridge          (BiMap, C channels)
        M^c_j <- (1 - a^c_j) M^c_j + a^c_j log X^c    (Frechet mean, K scales)
        Z     = sum_c pi_c sum_j w^c_j M^c_j          (log-domain combine)
        H_t+1 = W_2 exp(Z) W_2^T + ridge              (forecast, PD)
    """

    def __init__(self, N: int, channels: int = 8, scales: int = 4):
        super().__init__()
        self.N, self.K = N, scales
        eye = torch.eye(N, dtype=torch.float64)
        self.W1 = nn.Parameter(eye.repeat(channels, 1, 1)
                               + 0.01 * torch.randn(channels, N, N,
                                                    dtype=torch.float64))
        self.W2 = nn.Parameter(eye.clone()
                               + 0.01 * torch.randn(N, N,
                                                    dtype=torch.float64))
        # timescale weights a in (0,1), initialized spread per scale
        a0 = torch.logit(torch.tensor([0.02, 0.10, 0.35, 0.80][:scales],
                                      dtype=torch.float64))
        self.alpha_logit = nn.Parameter(a0.repeat(channels, 1).clone())
        self.mix_logit = nn.Parameter(torch.zeros(channels, scales,
                                                  dtype=torch.float64))
        self.chan_logit = nn.Parameter(torch.zeros(channels,
                                                   dtype=torch.float64))

    @staticmethod
    def _ridge(A):
        d = torch.diagonal(A, dim1=-2, dim2=-1).mean(-1)
        eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        return A + (1e-10 * d.clamp_min(1e-300))[..., None, None] * eye

    def init_state(self, Sigma0: torch.Tensor) -> torch.Tensor:
        """Memory bank (..., C, K, N, N) in log space, seeded with the
        transformed first observation."""
        X = self.W1 @ Sigma0.unsqueeze(-3) @ self.W1.transpose(-2, -1)
        L = _logm_sym(self._ridge(X))                     # (..., C, N, N)
        return L.unsqueeze(-3).expand(*L.shape[:-2], self.K,
                                      self.N, self.N).clone()

    def step(self, M: torch.Tensor, Sigma: torch.Tensor):
        """One recurrence + forecast. M: (..., C, K, N, N). Returns
        (M_next, H) with H the PD forecast of the next block."""
        X = self.W1 @ Sigma.unsqueeze(-3) @ self.W1.transpose(-2, -1)
        logX = _logm_sym(self._ridge(X))                  # (..., C, N, N)
        a = torch.sigmoid(self.alpha_logit)[..., None, None]   # (C,K,1,1)
        M = (1 - a) * M + a * logX.unsqueeze(-3)
        wj = torch.softmax(self.mix_logit, dim=-1)[..., None, None]
        pc = torch.softmax(self.chan_logit, dim=-1)[..., None, None]
        Z = ((M * wj).sum(-3) * pc).sum(-3)               # (..., N, N)
        H = self._ridge(self.W2 @ _expm_sym(Z)
                        @ self.W2.transpose(-2, -1))
        return M, H


def spdsru_forecast(Sigmas: np.ndarray, fit_end: int, val_end: int,
                    cfg: dict, seed: int = 0,
                    horizons=(1, 5)) -> tuple[dict, int]:
    """Train and run the SPD-SRU baseline under the shared protocol:
    same splits, QLIKE loss, optimizer recipe, early stopping on
    validation QLIKE, and alignment convention as the other learned
    models. Returns (forecasts, n_params); the training history of the
    last call is left in spdsru_forecast.last_history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    T, N, _ = Sigmas.shape
    Sig = torch.as_tensor(Sigmas, dtype=torch.float64)
    net = SPDSRU(N, cfg.get("spdsru_channels", 8),
                 cfg.get("spdsru_scales", 4))
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=cfg.get("lr", 3e-4),
                           weight_decay=cfg.get("weight_decay", 1e-5))
    from .state import qlike as qlike_t
    L = min(cfg.get("seq_len", 64), max(8, fit_end // 4))
    B = cfg.get("batch_size", 16)
    # The filter's schedule: the same number of updates per epoch, LR
    # warmup, ReduceLROnPlateau and the iterated endpoint loss terms at
    # cfg['horizons'].
    hz_train = tuple(cfg.get("horizons", horizons))
    max_h_tr = max(hz_train)
    steps_per_epoch = max(1, (fit_end - L - max_h_tr) // (B * L // 4))
    lr0 = cfg.get("lr", 3e-4)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=cfg.get("lr_plateau_factor", 0.5),
        patience=cfg.get("lr_plateau_patience", 4),
        min_lr=cfg.get("lr_min", 1e-5))
    warmup = cfg.get("warmup_epochs", 0)
    best_val, best_state, patience = np.inf, None, 0
    history = []

    @torch.no_grad()
    def _val_qlike():
        M = net.init_state(Sig[0:1])
        vals = []
        for t in range(val_end - 1):
            M, H = net.step(M, Sig[t: t + 1])
            if fit_end <= t + 1 < val_end:
                vals.append(qlike_t(H, Sig[t + 1: t + 2]).item())
        return float(np.mean(vals)) if vals else np.inf

    for epoch in range(cfg.get("epochs", 80)):
        net.train()
        if warmup and epoch < warmup:
            for g in opt.param_groups:
                g["lr"] = lr0 * (epoch + 1) / warmup
        for _ in range(steps_per_epoch):
            starts = np.random.randint(1, fit_end - L - 1 - max_h_tr, size=B)
            M = net.init_state(Sig[starts - 1])           # (B, C, K, N, N)
            losses = []
            for i in range(L - 1):
                obs = Sig[starts + i]
                M, H = net.step(M, obs)
                tgt = Sig[starts + i + 1]
                losses.append(qlike_t(H, tgt))
            loss = torch.stack(losses).mean()
            # endpoint terms, as in ngf.model.sequence_loss: iterate from
            # the last observation of the window, feeding the forecast
            # back in, and score every training horizon
            last = starts + L - 1
            Mi, Hi = net.step(M, Sig[last])
            for step_i in range(1, max_h_tr + 1):
                if step_i in hz_train:
                    loss = loss + qlike_t(
                        Hi, Sig[last + step_i]).mean() / len(hz_train)
                if step_i < max_h_tr:
                    Mi, Hi = net.step(Mi, Hi)
            if torch.isfinite(loss):
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), cfg.get("grad_clip_norm", 1.0))
                opt.step()
        net.eval()
        vl = _val_qlike()
        if epoch >= warmup:
            plateau.step(vl)
        history.append({"epoch": epoch, "val_qlike": vl,
                        "lr": opt.param_groups[0]["lr"]})
        if vl < best_val - 1e-5:
            best_val, patience = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.get("early_stopping_patience", 15):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    out = _empty(T, N, horizons)
    max_h = max(horizons)
    with torch.no_grad():
        M = net.init_state(Sig[0:1])
        for t in range(T - 1):
            M, H = net.step(M, Sig[t: t + 1])
            if 1 in horizons and t + 1 < T:
                out[1][t + 1] = H[0].numpy()
            if max_h > 1:                      # iterated multi-horizon
                Mi, Hi = M, H
                for hh in range(2, max_h + 1):
                    Mi, Hi = net.step(Mi, Hi)
                    if hh in horizons and t + hh < T:
                        out[hh][t + hh] = Hi[0].numpy()
    spdsru_forecast.last_history = history         # for the run log
    return out, n_params


# ═══════════════════════════════════════════════════════════════════════════
# Analytical nonlinear shrinkage (Ledoit and Wolf 2020), the correlation
# target of DCC-NL
# ═══════════════════════════════════════════════════════════════════════════

def analytical_nonlinear_shrinkage(X: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2020, Ann. Statist.) analytical nonlinear shrinkage.

    X: (n, p) demeaned observations, n > p (our regime: n ~ 1e4, p = 15).
    Returns the shrunk covariance V diag(dtilde) V^T, where V are the
    sample eigenvectors and dtilde the kernel-estimated oracle nonlinear
    shrinkage of the sample eigenvalues (Epanechnikov kernel, bandwidth
    h = n^{-1/3}; direct port of the published estimator, p <= n branch).
    """
    n, p = X.shape
    if n <= p:
        raise ValueError("analytical shrinkage implemented for n > p only")
    X = X - X.mean(0)
    S = X.T @ X / n
    lam, V = np.linalg.eigh(S)              # ascending
    lam = np.maximum(lam, 0.0)
    c = p / n
    h = n ** (-1 / 3)
    H = h * lam[None, :]                    # bandwidth per kernel center j
    Hs = np.maximum(H, 1e-300)
    x = (lam[:, None] - lam[None, :]) / Hs
    # kernel density estimate of the sample spectral density at lam_i
    ftilde = np.mean(np.maximum(1 - x ** 2 / 5.0, 0) / Hs, axis=1) \
        * (3 / (4 * np.sqrt(5)))
    # Hilbert transform of the kernel (closed form, Epanechnikov)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (np.sqrt(5) - x) / (np.sqrt(5) + x)
        logterm = np.log(np.abs(ratio))
    logterm[~np.isfinite(logterm)] = 0.0
    Hftemp = (-3 / (10 * np.pi)) * x + \
        (3 / (4 * np.sqrt(5) * np.pi)) * (1 - x ** 2 / 5.0) * logterm
    Hftilde = np.mean(Hftemp / Hs, axis=1)
    dtilde = lam / ((np.pi * c * lam * ftilde) ** 2 +
                    (1 - c - np.pi * c * lam * Hftilde) ** 2)
    dtilde = np.maximum(dtilde, 1e-12 * max(dtilde.max(), 1e-12))
    return (V * dtilde) @ V.T


def dcc_nl_forecast(returns: np.ndarray, fit_end: int,
                    horizons=(1, 5)) -> dict:
    """DCC-NL (Engle-Ledoit-Wolf 2019): scalar DCC(1,1)-GARCH(1,1) with
    the nonlinear-shrunk unconditional correlation target."""
    return dcc_forecast(returns, fit_end, horizons, corr_target="nl")


# ═══════════════════════════════════════════════════════════════════════════
# GROUSE and PETRELS: online subspace trackers embedded in the filter's
# rank-k-plus-diagonal reconstruction.
#
# For every block the tracker consumes the pseudo-observations
# v_i = sqrt(w_i) V_i (scaled eigenvectors of the observed covariance, so
# that sum_i v_i v_i^T equals it) and updates its subspace U_t. The forecast
# is
#
#     U_t B_t U_t^T + diag(resid),   B_t = U_t^T Sbar_t U_t,
#     resid = diag(Sbar_t - U_t B_t U_t^T)+,
#
# with Sbar_t the EWMA of the observed covariance, so that the tracker
# supplies only the subspace. The step size of GROUSE and the forgetting
# factor of PETRELS are selected on the validation sample by the mean QLIKE
# at h = 1.
# ═══════════════════════════════════════════════════════════════════════════

def _block_pseudo_obs(S: np.ndarray) -> np.ndarray:
    """Scaled eigenvectors of an SPD block: columns v_i = sqrt(w_i) V_i
    (descending), so sum_i v_i v_i^T = S. Shape (N, N), column = vector."""
    w, V = np.linalg.eigh(S)
    w = np.maximum(w[::-1], 0.0)
    V = V[:, ::-1]
    return V * np.sqrt(w)[None, :]


def _grouse_step(U: np.ndarray, v: np.ndarray, eta: float) -> np.ndarray:
    """One full-information GROUSE gradient step (Balzano et al. 2010)."""
    w = U.T @ v
    p = U @ w
    r = v - p
    nr, npp, nw = np.linalg.norm(r), np.linalg.norm(p), np.linalg.norm(w)
    if nr < 1e-12 or npp < 1e-12 or nw < 1e-12:
        return U
    sigma = nr * npp
    theta = eta * sigma
    return U + np.outer((np.cos(theta) - 1.0) * p / npp
                        + np.sin(theta) * r / nr, w / nw)


def _petrels_state(N: int, k: int, delta: float = 1e2):
    return np.eye(k) / delta               # R accumulator (k x k)


def _petrels_step(U: np.ndarray, R: np.ndarray, v: np.ndarray,
                  beta: float):
    """One full-information PETRELS step (Chi-Eldar-Calderbank 2013):
    RLS subspace update with forgetting factor beta, single shared
    accumulator in the fully observed setting."""
    w, *_ = np.linalg.lstsq(U, v, rcond=None)
    R = beta * R + np.outer(w, w)
    resid = v - U @ w
    U = U + np.outer(resid, np.linalg.solve(
        R + 1e-10 * np.eye(len(w)), w))
    return U, R


def _qr_orth(U: np.ndarray) -> np.ndarray:
    Q, Rm = np.linalg.qr(U)
    d = np.sign(np.diag(Rm))
    d[d == 0] = 1.0
    return Q * d[None, :]


def _tracker_run(Sigmas: np.ndarray, k: int, method: str, param: float,
                 ewma_lam: float, horizons):
    """Run one tracker over the whole series, in the shared alignment."""
    T, N, _ = Sigmas.shape
    out = _empty(T, N, horizons)
    _, V0 = np.linalg.eigh(Sigmas[0])
    U = V0[:, ::-1][:, :k].copy()
    R = _petrels_state(N, k) if method == "petrels" else None
    Sbar = Sigmas[0].copy()
    for t in range(T - 1):
        obs = _block_pseudo_obs(Sigmas[t])
        for i in range(N):
            v = obs[:, i]
            if method == "grouse":
                U = _grouse_step(U, v, param)
            else:
                U, R = _petrels_step(U, R, v, param)
        U = _qr_orth(U)
        Sbar = ewma_lam * Sbar + (1 - ewma_lam) * Sigmas[t]
        B = U.T @ Sbar @ U
        low = U @ B @ U.T
        resid = np.maximum(np.diag(Sbar - low), 1e-10)
        H = low + np.diag(resid)
        for h in horizons:                  # flat term structure, like EWMA
            if t + h < T:
                out[h][t + h] = H
    return out


def subspace_tracker_forecast(Sigmas: np.ndarray, k: int, fit_end: int,
                              val_end: int, method: str,
                              ewma_lam: float, param_grid,
                              horizons=(1, 5)) -> tuple[dict, float]:
    """GROUSE ("grouse") or PETRELS ("petrels") baseline. The tracker
    hyperparameter (step size / forgetting factor) is selected on the
    validation region [fit_end, val_end) by mean h=1 QLIKE, then the
    selected recursion's forecasts are returned for the full series.
    Returns (forecasts, selected_param)."""
    from .evaluation import qlike_series
    val_idx = np.arange(fit_end, val_end)
    best_param, best_loss, best_fc = None, np.inf, None
    for param in param_grid:
        fc = _tracker_run(Sigmas, k, method, param, ewma_lam, horizons)
        loss = np.nanmean(qlike_series(fc[1], Sigmas, val_idx))
        if np.isfinite(loss) and loss < best_loss:
            best_param, best_loss, best_fc = param, loss, fc
    if best_fc is None:                     # every grid point degenerate
        best_param = param_grid[0]
        best_fc = _tracker_run(Sigmas, k, method, best_param, ewma_lam,
                               horizons)
    return best_fc, float(best_param)
