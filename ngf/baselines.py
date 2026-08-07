"""Baselines (paper Sec. VI-D).

 (i)    EWMA (RiskMetrics, lambda = 0.94)
 (ii)   scalar DCC(1,1) with GARCH(1,1) marginals, fit on block returns
 (iii)  HAR-DRD: HAR on Cholesky factors of RCOV (Chiriac & Voev)
 (iv)   Ledoit-Wolf shrinkage of the trailing mean RCOV
 (v)    geodesic random walk / drift — geometry without learning
 (vi)   Euclidean vech-GRU — learning without geometry, parameter-matched
        to NGF; indefinite outputs are eigenvalue-repaired at evaluation
        only and the repair rate is reported.
 (vii)  DCC-NL — DCC dynamics with the Ledoit-Wolf (2020) analytical
        nonlinear shrinkage of the unconditional correlation target
        (Engle-Ledoit-Wolf 2019). Revision baseline, disclosed as such.
 (viii) GROUSE / PETRELS — hand-specified online subspace trackers
        slotted into the same rank-k-plus-diagonal state family as NGF
        (tracked subspace + EWMA-smoothed magnitudes), so the comparison
        isolates learned vs hand-specified *subspace* dynamics.
        Revision baselines, disclosed as such.

Every forecaster returns a dict {horizon: (T, N, N) array} where entry t
is the forecast of Sigma_{t} issued at t - horizon (NaN-padded where no
forecast exists), so all models share one alignment convention.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

from .geometry import grassmann_exp, grassmann_log
from .state import State, decompose, reconstruct


def _empty(T, N, horizons):
    return {h: np.full((T, N, N), np.nan) for h in horizons}


# ═══════════════════════════════════════════════════════════════════════════
# (i) EWMA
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


# ═══════════════════════════════════════════════════════════════════════════
# (ii) scalar DCC(1,1)-GARCH(1,1) on block returns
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
# (iii) HAR-DRD on Cholesky factors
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
# (iv) Ledoit-Wolf shrinkage of trailing mean RCOV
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
# (v) Geodesic random walk / drift (geometry, no learning)
# ═══════════════════════════════════════════════════════════════════════════

def geodesic_rw_forecast(Sigmas: np.ndarray, k: int, drift: bool = True,
                         rho: float = 0.5, horizons=(1, 5)) -> dict:
    """State-coordinate random walk with optional geodesic drift.

    RW: forecast(t+h | t) = Sigma(Pi(Sigma_t)).
    Drift: extrapolate along the connecting geodesic with shrink rho:
    U_{t+h|t} = Exp_{U_t}(h * rho * -Log_{U_t}(U_{t-1})), lambda and d
    linearly extrapolated with the same shrink.
    """
    T, N, _ = Sigmas.shape
    St = torch.as_tensor(Sigmas, dtype=torch.float64)
    out = _empty(T, N, horizons)
    prev = decompose(St[0:1], k)
    for t in range(1, T):
        cur = decompose(St[t: t + 1], k)
        for h in horizons:
            if t + h >= T:
                continue
            if not drift:
                fc = reconstruct(cur)[0].numpy()
            else:
                # damped extrapolation: geometric sum rho(1-rho^h)/(1-rho)
                # stays bounded in h (the v1 linear h*rho factor made this
                # baseline a strawman at h=5)
                fac = rho * (1 - rho ** h) / (1 - rho)
                back = grassmann_log(cur.U, prev.U)
                U_fc = grassmann_exp(cur.U, -fac * back)
                lam_fc = cur.lam + fac * (cur.lam - prev.lam)
                d_fc = cur.d + fac * (cur.d - prev.d)
                fc = reconstruct(State(U_fc, lam_fc, d_fc))[0].numpy()
            out[h][t + h] = fc
        prev = cur
    return out


# ═══════════════════════════════════════════════════════════════════════════
# (vi) Euclidean vech-GRU (learning, no geometry)
#
# Two coordinate systems:
#   "logchol" (default, the fair control): vech of the Cholesky factor
#     with log-diagonal. Bijective to R^D; reconstruction P P^T is PD for
#     every output, so the control trains against the SAME QLIKE loss as
#     NGF. This cell of the 2x2 is "learning without geometry" done
#     competently: PD is guaranteed by parameterization, not by a
#     Riemannian state space.
#   "raw" (appendix): vech(Sigma) with MSE training and eigenvalue repair
#     at evaluation — kept to document that naive Euclidean coordinates
#     degenerate (v1 result: 72-92% repair rates, QLIKE ~1e7).
# ═══════════════════════════════════════════════════════════════════════════

class VechGRU(nn.Module):
    def __init__(self, N: int, hidden: int):
        super().__init__()
        self.N = N
        self.D = N * (N + 1) // 2
        self.gru = nn.GRU(self.D, hidden, batch_first=True)
        self.head = nn.Linear(hidden, self.D)

    def forward(self, x, h0=None):
        y, hT = self.gru(x, h0)
        return self.head(y), hT


def _vech(S):
    N = S.shape[-1]
    i, j = np.tril_indices(N)
    return S[..., i, j]


def _unvech(v, N):
    i, j = np.tril_indices(N)
    S = np.zeros(v.shape[:-1] + (N, N))
    S[..., i, j] = v
    S[..., j, i] = v
    return S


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


def match_hidden_size(N: int, k: int, cfg: dict) -> int:
    """Pick the vech-GRU hidden size that parameter-matches NGF."""
    from .model import NGF
    target = sum(p.numel() for p in NGF(N, k, cfg).parameters())
    best, best_err = 8, float("inf")
    D = N * (N + 1) // 2
    for Hh in range(8, 512):
        n = 3 * (D * Hh + Hh * Hh + 2 * Hh) + (Hh * D + D)
        err = abs(n - target)
        if err < best_err:
            best, best_err = Hh, err
    return best


def vech_gru_forecast(Sigmas: np.ndarray, fit_end: int, val_end: int,
                      cfg: dict, k: int, seed: int = 0,
                      horizons=(1, 5)) -> tuple[dict, float]:
    """Parameter-matched Euclidean control. Coordinates from
    cfg['vech_coords']:

    "logchol": trains against the same QLIKE loss as NGF (outputs PD by
    parameterization; repair rate is structurally 0).
    "raw": v1 behavior — MSE on vech(Sigma), eigenvalue repair at eval
    only, repair rate reported (appendix documentation of degeneracy).
    """
    if cfg.get("vech_coords", "logchol") == "logchol":
        return _vech_gru_logchol(Sigmas, fit_end, val_end, cfg, k, seed,
                                 horizons)
    return _vech_gru_raw(Sigmas, fit_end, val_end, cfg, k, seed, horizons)


def _vech_gru_logchol(Sigmas, fit_end, val_end, cfg, k, seed,
                      horizons) -> tuple[dict, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    T, N, _ = Sigmas.shape
    Z_np = _logchol_np(Sigmas)
    mu, sd = Z_np[:fit_end].mean(0), Z_np[:fit_end].std(0) + 1e-12
    Zt = torch.as_tensor((Z_np - mu) / sd, dtype=torch.float64)
    mu_t = torch.as_tensor(mu); sd_t = torch.as_tensor(sd)
    Sig_t = torch.as_tensor(Sigmas, dtype=torch.float64)
    hidden = match_hidden_size(N, k, cfg)
    net = VechGRU(N, hidden).double()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.get("lr", 3e-4),
                           weight_decay=cfg.get("weight_decay", 1e-5))
    from .state import qlike as qlike_t
    L = min(cfg.get("seq_len", 64), max(8, fit_end // 4))
    best_val, best_state, patience = np.inf, None, 0

    def _qlike_of(zhat, targets):
        H = _logchol_reconstruct_torch(zhat * sd_t + mu_t, N)
        return qlike_t(H, targets)

    for epoch in range(cfg.get("epochs", 80)):
        net.train()
        starts = np.random.randint(0, fit_end - L - 1, size=64)
        batch = torch.stack([Zt[s: s + L] for s in starts])
        targ = torch.stack([Sig_t[s + 1: s + L + 1] for s in starts])
        pred, _ = net(batch)
        loss = _qlike_of(pred, targ).mean()
        if torch.isfinite(loss):
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),
                                           cfg.get("grad_clip_norm", 1.0))
            opt.step()
        net.eval()
        with torch.no_grad():
            pv, _ = net(Zt[:val_end - 1].unsqueeze(0))
            vl = _qlike_of(pv[0, fit_end - 1:],
                           Sig_t[fit_end: val_end]).mean().item()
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
        h = None
        for t in range(1, T):
            y, h = net(Zt[t - 1: t].unsqueeze(0), h)
            h_step = h
            yy = y
            for step_i in range(1, max(horizons) + 1):
                z_next = yy[:, -1:, :]
                if step_i in horizons and (t - 1 + step_i) < T:
                    H = _logchol_reconstruct_torch(
                        z_next[0, 0] * sd_t + mu_t, N)
                    out[step_i][t - 1 + step_i] = H.numpy()
                yy, h_step = net(z_next, h_step)
    return out, 0.0                      # PD by parameterization — no repairs


def _vech_gru_raw(Sigmas, fit_end, val_end, cfg, k, seed,
                  horizons) -> tuple[dict, float]:
    """v1 raw-vech control (appendix): MSE training, repair at eval."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    T, N, _ = Sigmas.shape
    V = _vech(Sigmas)
    mu, sd = V[:fit_end].mean(0), V[:fit_end].std(0) + 1e-12
    Z = (V - mu) / sd
    Zt = torch.as_tensor(Z, dtype=torch.float32)
    hidden = match_hidden_size(N, k, cfg)
    net = VechGRU(N, hidden)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    L = min(cfg.get("seq_len", 64), max(8, fit_end // 4))
    best_val, best_state, patience = np.inf, None, 0
    for epoch in range(cfg.get("epochs", 60)):
        net.train()
        starts = np.random.randint(0, fit_end - L - 1, size=64)
        batch = torch.stack([Zt[s: s + L] for s in starts])
        target = torch.stack([Zt[s + 1: s + L + 1] for s in starts])
        pred, _ = net(batch)
        loss = ((pred - target) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        net.eval()
        with torch.no_grad():
            pv, _ = net(Zt[:val_end - 1].unsqueeze(0))
            vl = ((pv[0, fit_end - 1:] - Zt[fit_end: val_end]) ** 2).mean().item()
        if vl < best_val - 1e-5:
            best_val, patience = vl, 0
            best_state = {kk: v.clone() for kk, v in net.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.get("early_stopping_patience", 10):
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    out = _empty(T, N, horizons)
    n_rep, n_tot = 0, 0
    with torch.no_grad():
        h = None
        for t in range(1, T):
            # h has consumed indices 0..t-2; consume t-1 -> predict index t
            y, h = net(Zt[t - 1: t].unsqueeze(0), h)
            h_step = h
            preds = {}
            yy = y
            for step_i in range(1, max(horizons) + 1):
                z_next = yy[:, -1:, :]
                if step_i in horizons:
                    preds[step_i] = z_next[0, 0].numpy()
                yy, h_step = net(z_next, h_step)
            for hz, zv in preds.items():
                tt = t - 1 + hz
                if tt < T:
                    v = zv * sd + mu
                    S = _unvech(v, N)
                    w, Vv = np.linalg.eigh(S)
                    n_tot += 1
                    if w.min() <= 0:
                        n_rep += 1
                        w = np.maximum(w, 1e-8 * max(w.max(), 1e-8))
                        S = (Vv * w) @ Vv.T
                    out[hz][tt] = S
    repair_rate = n_rep / max(n_tot, 1)
    return out, repair_rate


# ═══════════════════════════════════════════════════════════════════════════
# (ix) SPD-SRU: manifold-deep-learning baseline (Chakraborty et al.,
# NeurIPS 2018 class). A recurrent model whose hidden state IS a bank of
# SPD matrices: BiMap-style congruence transforms of the observed RCOV,
# multi-timescale weighted Frechet-mean recurrence (Log-Euclidean metric,
# where the weighted Frechet mean is the convex combination in log
# space), and a congruence output map. Every intermediate quantity and
# every forecast is PD by construction. Deliberately parsimonious, as
# the class's own papers emphasize (~2k parameters here); trained on the
# same QLIKE loss, splits, and recipe as the other learned models.
# Revision baseline, disclosed as such.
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
        self.N, self.C, self.K = N, channels, scales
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
    models. Returns (forecasts, n_params)."""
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
    steps_per_epoch = cfg.get("spdsru_steps_per_epoch", 4)
    best_val, best_state, patience = np.inf, None, 0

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
        for _ in range(steps_per_epoch):
            starts = np.random.randint(1, fit_end - L - 1, size=B)
            M = net.init_state(Sig[starts - 1])           # (B, C, K, N, N)
            losses = []
            for i in range(L):
                obs = Sig[starts + i]
                M, H = net.step(M, obs)
                tgt = Sig[starts + i + 1]
                losses.append(qlike_t(H, tgt))
            loss = torch.stack(losses).mean()
            if torch.isfinite(loss):
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), cfg.get("grad_clip_norm", 1.0))
                opt.step()
        net.eval()
        vl = _val_qlike()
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
    return out, n_params
# shrinkage of the unconditional correlation target (Engle-Ledoit-Wolf).
# Revision baseline (paper Sec. VI-D), run under the unchanged protocol.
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
# (viii) GROUSE / PETRELS: hand-specified online subspace trackers slotted
# into the same rank-k-plus-diagonal reconstruction as NGF.
#
# Per observed block, the tracker consumes the block's pseudo-observation
# vectors v_i = sqrt(w_i) V_i (scaled eigenvectors of Sigma_obs_t, so that
# sum_i v_i v_i^T = Sigma_obs_t exactly) and updates its subspace U_t.
# The forecast reconstructs inside the state family:
#
#     Sigma_hat(t+h | t) = U_t B_t U_t^T + diag(resid),
#     B_t = U_t^T Sbar_t U_t,   resid = diag(Sbar_t - U_t B_t U_t^T)+,
#
# with Sbar_t the EWMA-smoothed RCOV (same lambda as the EWMA baseline).
# This makes the comparison a controlled one: the magnitude smoothing is
# EWMA's, the reconstruction family is NGF's, and the ONLY moving part is
# who supplies the subspace dynamics — a hand-specified tracker here, the
# learned tangent-space transition in NGF. Tracker hyperparameters (GROUSE
# step size / PETRELS forgetting factor) are selected on the validation
# region only, by mean h=1 QLIKE, then frozen (paper protocol).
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
                 ewma_lam: float, horizons,
                 collect_subspaces: bool = False):
    """Run one tracker over the full series; shared alignment convention.
    With collect_subspaces=True, also returns U_hist of shape (T, N, k):
    U_hist[t] is the tracked subspace known after processing block t
    (post-orthonormalization) — the same causality convention as the
    filtered/raw subspaces in the readout comparison."""
    T, N, _ = Sigmas.shape
    out = _empty(T, N, horizons)
    w0, V0 = np.linalg.eigh(Sigmas[0])
    U = V0[:, ::-1][:, :k].copy()
    R = _petrels_state(N, k) if method == "petrels" else None
    Sbar = Sigmas[0].copy()
    U_hist = np.empty((T, N, k)) if collect_subspaces else None
    for t in range(T - 1):
        obs = _block_pseudo_obs(Sigmas[t])
        for i in range(N):
            v = obs[:, i]
            if method == "grouse":
                U = _grouse_step(U, v, param)
            else:
                U, R = _petrels_step(U, R, v, param)
        U = _qr_orth(U)
        if collect_subspaces:
            U_hist[t] = U
        Sbar = ewma_lam * Sbar + (1 - ewma_lam) * Sigmas[t]
        B = U.T @ Sbar @ U
        low = U @ B @ U.T
        resid = np.maximum(np.diag(Sbar - low), 1e-10)
        H = low + np.diag(resid)
        for h in horizons:                  # flat term structure, like EWMA
            if t + h < T:
                out[h][t + h] = H
    if collect_subspaces:
        U_hist[T - 1] = U
        return out, U_hist
    return out


def subspace_tracker_forecast(Sigmas: np.ndarray, k: int, fit_end: int,
                              val_end: int, method: str,
                              ewma_lam: float = 0.94,
                              param_grid=None,
                              horizons=(1, 5)) -> tuple[dict, float]:
    """GROUSE ("grouse") or PETRELS ("petrels") baseline. The tracker
    hyperparameter (step size / forgetting factor) is selected on the
    validation region [fit_end, val_end) by mean h=1 QLIKE, then the
    selected recursion's forecasts are returned for the full series.
    Returns (forecasts, selected_param)."""
    from .evaluation import qlike_series
    if param_grid is None:
        param_grid = ([0.003, 0.01, 0.03, 0.1, 0.3] if method == "grouse"
                      else [0.90, 0.95, 0.98, 0.995])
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
