"""Evaluation: QLIKE series, Diebold-Mariano, Model Confidence Set,
GMV portfolios, and state readouts (velocity CUSUM, projection residual).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ═══════════════════════════════════════════════════════════════════════════
# QLIKE loss series
# ═══════════════════════════════════════════════════════════════════════════

def qlike_np(H: np.ndarray, S: np.ndarray) -> float:
    """Multivariate QLIKE for a single (N, N) pair (numpy)."""
    N = H.shape[-1]
    Hs = np.linalg.solve(H, S)
    sign_h, ld_h = np.linalg.slogdet(H)
    sign_s, ld_s = np.linalg.slogdet(S)
    if sign_h <= 0 or sign_s <= 0:
        return np.nan
    return float(np.trace(Hs) - (ld_s - ld_h) - N)


def qlike_series(forecasts: np.ndarray, targets: np.ndarray,
                 idx: np.ndarray) -> np.ndarray:
    """QLIKE_t for target indices idx where a forecast exists (else NaN)."""
    out = np.full(len(idx), np.nan)
    for i, t in enumerate(idx):
        H = forecasts[t]
        if np.any(np.isnan(H)):
            continue
        out[i] = qlike_np(H, targets[t])
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Diebold-Mariano with Newey-West HAC variance
# ═══════════════════════════════════════════════════════════════════════════

def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1):
    """DM test of H0: E[loss_a - loss_b] = 0. NW truncation lag
    max(h - 1, 1) plus the automatic floor; returns (stat, p, mean_diff).
    Negative stat => model a better."""
    d = loss_a - loss_b
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 10:
        return np.nan, np.nan, np.nan
    dbar = d.mean()
    L = max(h - 1, 1)
    gamma0 = np.mean((d - dbar) ** 2)
    var = gamma0
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1)
        cov = np.mean((d[l:] - dbar) * (d[:-l] - dbar))
        var += 2 * w * cov
    var = max(var, 1e-300)
    stat = dbar / np.sqrt(var / T)
    # Harvey-Leybourne-Newbold small-sample correction
    corr = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat *= corr
    p = 2 * (1 - stats.t.cdf(abs(stat), df=T - 1))
    return float(stat), float(p), float(dbar)


# ═══════════════════════════════════════════════════════════════════════════
# Model Confidence Set (Hansen, Lunde & Nason 2011), T_max statistic,
# circular block bootstrap
# ═══════════════════════════════════════════════════════════════════════════

def mcs(losses: dict[str, np.ndarray], alpha: float = 0.10,
        n_boot: int = 1000, block_len: int = 25, seed: int = 0):
    """losses: {model: (T,) loss series on a common index}. Returns
    (surviving set, {model: p-value at elimination})."""
    rng = np.random.RandomState(seed)
    names = list(losses.keys())
    L = np.column_stack([losses[m] for m in names])
    mask = np.all(np.isfinite(L), axis=1)
    L = L[mask]
    T = len(L)
    # circular block bootstrap indices, shared across the sequential test
    n_blocks = int(np.ceil(T / block_len))
    boot_idx = np.empty((n_boot, n_blocks * block_len), dtype=int)
    for b in range(n_boot):
        starts = rng.randint(0, T, n_blocks)
        boot_idx[b] = (starts[:, None] + np.arange(block_len)).ravel() % T
    boot_idx = boot_idx[:, :T]

    included = list(range(len(names)))
    pvals = {}
    p_running = 0.0
    while len(included) > 1:
        Li = L[:, included]
        dbar_i = Li.mean(0)                       # mean loss per model
        d_ij = dbar_i[:, None] - dbar_i[None, :]  # pairwise mean diffs
        # bootstrap variance of pairwise differences
        boot_means = np.stack([Li[boot_idx[b]].mean(0) for b in range(n_boot)])
        boot_d = boot_means[:, :, None] - boot_means[:, None, :]
        var_ij = np.mean((boot_d - d_ij[None]) ** 2, axis=0) + 1e-300
        t_ij = d_ij / np.sqrt(var_ij)
        T_max = t_ij.max()
        boot_t = (boot_d - d_ij[None]) / np.sqrt(var_ij[None])
        T_max_boot = boot_t.max(axis=(1, 2))
        p = np.mean(T_max_boot >= T_max)
        p_running = max(p_running, p)
        worst = int(np.argmax(t_ij.max(axis=1)))
        pvals[names[included[worst]]] = float(p_running)
        if p > alpha:
            break
        included.pop(worst)
    surviving = [names[i] for i in included]
    for m in surviving:
        pvals.setdefault(m, 1.0)
    return surviving, pvals


# ═══════════════════════════════════════════════════════════════════════════
# Economic significance: global minimum-variance portfolios
# ═══════════════════════════════════════════════════════════════════════════

def gmv_backtest(forecasts: np.ndarray, targets: np.ndarray,
                 idx: np.ndarray, blocks_per_year: float) -> dict:
    """GMV weights w = Sigma^{-1} 1 / (1' Sigma^{-1} 1) from each forecast;
    realized portfolio variance from the *realized* covariance of the same
    block; annualized realized variance and mean turnover."""
    N = targets.shape[-1]
    ones = np.ones(N)
    w_prev, tos, vars_ = None, [], []
    for t in idx:
        H = forecasts[t]
        if np.any(np.isnan(H)):
            continue
        x = np.linalg.solve(H, ones)
        w = x / (ones @ x)
        vars_.append(w @ targets[t] @ w)
        if w_prev is not None:
            tos.append(np.abs(w - w_prev).sum())
        w_prev = w
    return {
        "realized_var_ann": float(np.mean(vars_) * blocks_per_year),
        "mean_turnover": float(np.mean(tos)) if tos else np.nan,
        "n_blocks": len(vars_),
    }


# ═══════════════════════════════════════════════════════════════════════════
# State readouts: CUSUM on subspace velocity; projection residual
# ═══════════════════════════════════════════════════════════════════════════

def cusum_alarms(v: np.ndarray, kappa: float = 0.5, hthr: float = 8.0,
                 calib_frac: float = 0.3, center: float | None = None,
                 scale: float | None = None) -> np.ndarray:
    """One-sided CUSUM on a velocity series. Center/scale default to
    median/MAD of the first `calib_frac` of the series, or are passed in
    frozen from a calibration region. The statistic resets after each
    alarm."""
    if center is None or scale is None:
        n0 = max(int(len(v) * calib_frac), 10)
        center = np.median(v[:n0])
        scale = np.median(np.abs(v[:n0] - center)) + 1e-12
    z = (v - center) / (1.4826 * scale)
    s, alarms = 0.0, np.zeros(len(v), dtype=bool)
    for t in range(len(v)):
        s = max(0.0, s + z[t] - kappa)
        if s > hthr:
            alarms[t] = True
            s = 0.0
    return alarms


def detection_metrics(alarms: np.ndarray, labels: np.ndarray,
                      max_delay: int = 10) -> dict:
    """Detection rate (alarm within max_delay blocks of a labeled event
    onset), mean delay among detections, false alarms per 1000 blocks."""
    onsets = np.where(np.diff(labels.astype(int), prepend=0) == 1)[0]
    detected, delays = 0, []
    used = np.zeros(len(alarms), dtype=bool)
    for o in onsets:
        win = alarms[o: o + max_delay + 1]
        hit = np.where(win)[0]
        if len(hit):
            detected += 1
            delays.append(int(hit[0]))
            used[o + hit[0]] = True
    fa = int(np.sum(alarms & ~labels & ~used))
    quiet = max(int(np.sum(~labels)), 1)
    return {
        "detection_rate": detected / max(len(onsets), 1),
        "mean_delay": float(np.mean(delays)) if delays else np.nan,
        "false_alarms_per_1k": 1000.0 * fa / quiet,
        "n_events": int(len(onsets)),
    }


def calibrate_cusum(v_val: np.ndarray, labels_val: np.ndarray,
                    kappa_grid, h_grid, fa_cap_per_1k: float = 20.0):
    """Grid-sweep (kappa, h) on the VALIDATION region only: maximize
    detection rate subject to a false-alarm cap; ties broken by fewer
    false alarms, then lower mean delay. Returns
    (kappa, h, center, scale, val_metrics) — apply frozen to test."""
    center = float(np.median(v_val))
    scale = float(np.median(np.abs(v_val - center)) + 1e-12)
    best, best_key = None, None
    for kap in kappa_grid:
        for hthr in h_grid:
            alarms = cusum_alarms(v_val, kap, hthr,
                                  center=center, scale=scale)
            m = detection_metrics(alarms, labels_val)
            if m["false_alarms_per_1k"] > fa_cap_per_1k:
                continue
            delay = m["mean_delay"] if np.isfinite(m["mean_delay"] or np.nan) else 1e9
            key = (m["detection_rate"], -m["false_alarms_per_1k"], -delay)
            if best_key is None or key > best_key:
                best_key, best = key, (kap, hthr, center, scale, m)
    if best is None:                      # nothing under the FA cap
        kap, hthr = min(kappa_grid), max(h_grid)
        alarms = cusum_alarms(v_val, kap, hthr, center=center, scale=scale)
        best = (kap, hthr, center, scale, detection_metrics(alarms, labels_val))
    return best


def projection_residual(U_seq: np.ndarray, R_blocks: np.ndarray) -> np.ndarray:
    """a_t = ||(I - U U^T) R_t||_F / ||R_t||_F with U the *previous*
    filtered subspace (strictly causal) and R_t the matrix of within-block
    returns (here approximated by the Cholesky factor of the block RCOV,
    which spans the same column space)."""
    out = np.full(len(R_blocks), np.nan)
    for t in range(1, len(R_blocks)):
        U = U_seq[t - 1]
        R = R_blocks[t]
        nr = np.linalg.norm(R)
        if nr < 1e-300:
            continue
        out[t] = np.linalg.norm(R - U @ (U.T @ R)) / nr
    return out


def roc_curve_np(score: np.ndarray, labels: np.ndarray, n_thresh: int = 200):
    m = np.isfinite(score)
    s, y = score[m], labels[m].astype(bool)
    ts = np.quantile(s, np.linspace(0, 1, n_thresh))
    tpr, fpr = [], []
    P, Nn = max(y.sum(), 1), max((~y).sum(), 1)
    for th in ts[::-1]:
        pred = s >= th
        tpr.append((pred & y).sum() / P)
        fpr.append((pred & ~y).sum() / Nn)
    auc = float(np.trapezoid(tpr, fpr))
    return np.array(fpr), np.array(tpr), auc
