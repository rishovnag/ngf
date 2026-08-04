"""Baselines (paper Sec. VI-D).

 (i)   EWMA (RiskMetrics, lambda = 0.94)
 (ii)  scalar DCC(1,1) with GARCH(1,1) marginals, fit on block returns
 (iii) HAR-DRD: HAR on Cholesky factors of RCOV (Chiriac & Voev)
 (iv)  Ledoit-Wolf shrinkage of the trailing mean RCOV
 (v)   geodesic random walk / drift — geometry without learning
 (vi)  Euclidean vech-GRU — learning without geometry, parameter-matched
       to NGF; indefinite outputs are eigenvalue-repaired at evaluation
       only and the repair rate is reported.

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


def dcc_forecast(returns: np.ndarray, fit_end: int, horizons=(1, 5)) -> dict:
    """Scalar DCC(1,1)-GARCH(1,1). Parameters fit on returns[:fit_end]
    (train+val); recursions run through the whole series. Multi-horizon
    forecasts iterate the GARCH variances and hold R_{t+1} (standard
    approximation)."""
    T, N = returns.shape
    r = returns - returns[:fit_end].mean(0)
    params = [_garch11_fit(r[:fit_end, i]) for i in range(N)]
    sig2 = np.stack([_garch11_sigma2(r[:, i], *params[i]) for i in range(N)], 1)
    eps = r / np.sqrt(sig2[:-1])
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
                back = grassmann_log(cur.U, prev.U)
                U_fc = grassmann_exp(cur.U, -h * rho * back)
                lam_fc = cur.lam + h * rho * (cur.lam - prev.lam)
                d_fc = cur.d + h * rho * (cur.d - prev.d)
                fc = reconstruct(State(U_fc, lam_fc, d_fc))[0].numpy()
            out[h][t + h] = fc
        prev = cur
    return out


# ═══════════════════════════════════════════════════════════════════════════
# (vi) Euclidean vech-GRU (learning, no geometry)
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
    """Train on [0, fit_end), validate on [fit_end, val_end), forecast
    everywhere. Trains with Frobenius MSE on standardized vech coordinates
    (indefinite outputs make QLIKE undefined — that is the point of the
    control); repairs indefinite forecasts at evaluation only and returns
    the repair rate alongside the forecasts."""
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
