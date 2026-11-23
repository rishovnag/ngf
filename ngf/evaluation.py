"""Evaluation: QLIKE loss series, the Diebold-Mariano test and the
model confidence set. The portfolio backtest and the second loss are in
scripts/combination_analysis.py, which scores the stored forecasts.
"""
from __future__ import annotations

import numpy as np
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
    """Test of H0: E[loss_a - loss_b] = 0 with a Newey-West variance at
    truncation lag max(h - 1, 1) and the small-sample correction of
    Harvey, Leybourne and Newbold. Returns (stat, p, mean difference); a
    negative statistic favors a."""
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
    # bootstrap means of every model, computed once: the mean of a column
    # does not depend on which other models are still in the set
    boot_means_all = np.stack([L[boot_idx[b]].mean(0)
                               for b in range(n_boot)])

    included = list(range(len(names)))
    pvals = {}
    p_running = 0.0
    while len(included) > 1:
        Li = L[:, included]
        dbar_i = Li.mean(0)                       # mean loss per model
        d_ij = dbar_i[:, None] - dbar_i[None, :]  # pairwise mean diffs
        # bootstrap variance of pairwise differences
        boot_means = boot_means_all[:, included]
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
