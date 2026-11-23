"""Data: minute bars -> realized covariance of intraday blocks, and the
intraday level factor.

Input:   {data_dir}/{SYMBOL}_minute.csv with columns
         date (%Y-%m-%d %H:%M:%S), open, high, low, close, volume.

Output:  a store (npz) with, for every intraday block,
         rcov          subsampled realized covariance (five-minute returns,
                       averaged over the five offset grids), (T, N, N)
         block_ret     log return over the block, (T, N)
         exog          exogenous features x_t, (T, 4)
         session_date, block_id, ts_end, symbols
         floored_frac  share of blocks to which the eigenvalue floor applies

The corporate-action audit flags every overnight log return above
`overnight_jump_flag` in magnitude and compares its implied price ratio
with round split ratios. Targets are built strictly within sessions, so
the audit is a disclosure and not a correction.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

FRACTIONS = np.array([2.0, 3.0, 4.0, 5.0, 10.0, 1.5, 2.5,
                      0.5, 1 / 3, 0.25, 0.2, 0.1, 2 / 3, 0.4])


# ═══════════════════════════════════════════════════════════════════════════
# Loading and alignment
# ═══════════════════════════════════════════════════════════════════════════

def load_minute_panel(cfg: dict) -> pd.DataFrame:
    """Load all symbols, trim auction bars, inner-join timestamps.

    Returns a wide close-price DataFrame (T_minutes x N), DatetimeIndex.
    """
    closes = {}
    for sym in cfg["stock_list"]:
        path = os.path.join(cfg["data_dir"], f"{sym}_minute.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path} — expected {{SYMBOL}}_minute.csv per symbol")
        df = pd.read_csv(path)
        df["_ts"] = pd.to_datetime(df["date"], format=cfg["date_format"])
        df = df.sort_values("_ts").drop_duplicates("_ts")
        df = _trim_auction_bars(df, cfg["trim_auction_bars"])
        closes[sym] = df.set_index("_ts")["close"].astype(float)
    panel = pd.DataFrame(closes).dropna(how="any")
    panel = panel[(panel > 0).all(axis=1)]
    return panel


def _trim_auction_bars(df: pd.DataFrame, n_bars: int) -> pd.DataFrame:
    if n_bars <= 0:
        return df
    day = df["_ts"].dt.date
    pos = df.groupby(day).cumcount()
    cnt = df.groupby(day)["_ts"].transform("count")
    return df[(pos >= n_bars) & (pos < cnt - n_bars)]


# ═══════════════════════════════════════════════════════════════════════════
# Corporate-action audit
# ═══════════════════════════════════════════════════════════════════════════

def corporate_action_audit(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Flag |overnight log-return| > threshold; match to round split ratios."""
    rows = []
    day = pd.Series(panel.index.date, index=panel.index)
    last = panel.groupby(day.values).last()
    first = panel.groupby(day.values).first()
    overnight = np.log(first.values[1:] / last.values[:-1])
    dates = first.index[1:]
    thr = cfg["overnight_jump_flag"]
    for i, dt in enumerate(dates):
        for j, sym in enumerate(panel.columns):
            r = overnight[i, j]
            if abs(r) > thr:
                ratio = np.exp(-r)  # implied price ratio prev/next
                errs = np.abs(np.log(ratio / FRACTIONS))
                best = int(np.argmin(errs))
                rows.append({
                    "date": dt, "symbol": sym, "overnight_logret": r,
                    "implied_ratio": ratio,
                    "nearest_round_ratio": float(FRACTIONS[best]),
                    "log_error_vs_round": float(errs[best]),
                    "looks_like_split": bool(errs[best] < 0.05),
                })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# Realized covariance of a block
# ═══════════════════════════════════════════════════════════════════════════

def rcov_subsampled(logp: np.ndarray, grid: int) -> np.ndarray:
    """Subsampled RCOV: average over `grid` offset grids of `grid`-minute
    returns. logp: (m+1, N) log-prices at 1-minute marks within the block."""
    N = logp.shape[1]
    out = np.zeros((N, N))
    n_used = 0
    for off in range(grid):
        pts = logp[off::grid]
        if len(pts) < 2:
            continue
        r = np.diff(pts, axis=0)
        out += r.T @ r
        n_used += 1
    return out / max(n_used, 1)


def ensure_pd(S: np.ndarray, floor_frac: float = 1e-8):
    """Floor the eigenvalues of a realized covariance at floor_frac times
    their mean. Returns (S, was_floored). Applied to targets only: the
    forecasts of every model are positive definite by construction."""
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    floor = floor_frac * max(w.mean(), 1e-300)
    if w.min() > floor:
        return S, False
    w = np.maximum(w, floor)
    return (V * w) @ V.T, True


# ═══════════════════════════════════════════════════════════════════════════
# Block construction
# ═══════════════════════════════════════════════════════════════════════════

def build_rcov_store(cfg: dict, panel: pd.DataFrame | None = None) -> dict:
    """Slice each session into `blocks_per_session` equal blocks and
    compute the subsampled realized covariance of every block."""
    if panel is None:
        panel = load_minute_panel(cfg)
    N = panel.shape[1]
    B = cfg["blocks_per_session"]

    sess_dates, block_ids, ts_end = [], [], []
    subs, brets = [], []
    n_floored = 0

    day = pd.Series(panel.index.date, index=panel.index)
    for d, chunk in panel.groupby(day.values):
        if len(chunk) < cfg["min_bars_per_session"]:
            continue
        logp = np.log(chunk.values)
        edges = np.linspace(0, len(logp) - 1, B + 1).round().astype(int)
        for b in range(B):
            seg = logp[edges[b]: edges[b + 1] + 1]
            if len(seg) < cfg["grid_minutes"] * 3:
                continue
            S_sub, floored = ensure_pd(
                rcov_subsampled(seg, cfg["grid_minutes"]))
            n_floored += floored
            subs.append(S_sub)
            brets.append(seg[-1] - seg[0])        # block log-return (N,)
            sess_dates.append(str(d)); block_ids.append(b)
            ts_end.append(str(chunk.index[edges[b + 1]]))

    store = {
        "rcov": np.stack(subs), "block_ret": np.stack(brets),
        "session_date": np.array(sess_dates), "block_id": np.array(block_ids),
        "ts_end": np.array(ts_end), "symbols": np.array(list(panel.columns)),
        "floored_frac": np.array(n_floored / max(len(subs), 1)),
    }
    store["exog"] = exogenous_features(store, cfg)
    return store


def exogenous_features(store: dict, cfg: dict) -> np.ndarray:
    """x_t: realized-volatility ratio (fast/slow mean total variance),
    cross-sectional vol dispersion, calendar phase (sin, cos of block
    within session). Uses only information available at block t."""
    S = store["rcov"]
    tot = np.log(np.trace(S, axis1=1, axis2=2) + 1e-300)
    fast = pd.Series(tot).rolling(5, min_periods=1).mean()
    slow = pd.Series(tot).rolling(25, min_periods=1).mean()
    vols = np.sqrt(np.maximum(np.diagonal(S, axis1=1, axis2=2), 1e-300))
    disp = np.log(vols).std(axis=1)
    B = cfg["blocks_per_session"]
    phase = 2 * np.pi * store["block_id"].astype(float) / B
    x = np.column_stack([(fast - slow).values, disp,
                         np.sin(phase), np.cos(phase)])
    return np.nan_to_num(x).astype(np.float64)


# ═══════════════════════════════════════════════════════════════════════════
# Intraday level factor
# ═══════════════════════════════════════════════════════════════════════════


def phase_factors(Sigmas: np.ndarray, block_id: np.ndarray, fit_end: int,
                  n_phase: int) -> np.ndarray:
    """s_b = mean trace of RCOV in block position b over the training
    region, divided by the overall training mean trace."""
    tot = np.trace(Sigmas, axis1=1, axis2=2)
    tr = np.arange(len(Sigmas)) < fit_end
    s_b = np.array([tot[tr & (block_id == b)].mean() for b in range(n_phase)])
    return s_b / tot[tr].mean()


def deseasonalize_store(store: dict, fit_end: int,
                        n_phase: int) -> tuple[dict, dict]:
    """The store with the intraday level factor removed: Sigma_t / s_{b(t)}
    for the realized covariance and r_t / sqrt(s_{b(t)}) for the block
    returns, with s_b the phase factors on the training sample
    [0, fit_end). Nothing after fit_end enters the factors. The exogenous
    features are left as built (the volatility ratio is a difference of
    session-length and week-length means, the dispersion is scale-free).

    Returns (store, season) with season = {"s_b": (n_phase,), "factor":
    (T,)}; a forecast of block t made on the deseasonalized scale is
    returned to the original scale by `reseasonalize`, i.e. multiplied by
    season["factor"][t], the factor of the target block. QLIKE is
    invariant to a common rescaling of forecast and target, so the loss
    of a model is the same on either scale."""
    s_b = phase_factors(store["rcov"], store["block_id"], fit_end, n_phase)
    fac = s_b[store["block_id"]]
    out = dict(store)
    out["rcov"] = store["rcov"] / fac[:, None, None]
    out["block_ret"] = store["block_ret"] / np.sqrt(fac)[:, None]
    return out, {"s_b": s_b, "factor": fac}


def reseasonalize(fc: dict, season: dict | None) -> dict:
    """Forecasts {h: (T, N, N)} in the shared alignment (entry t is the
    forecast of block t) back on the original scale. No-op when the run
    is not deseasonalized (season is None)."""
    if season is None:
        return fc
    f = season["factor"][:, None, None]
    return {h: np.asarray(F) * f for h, F in fc.items()}


def conditioning_report(store: dict) -> pd.DataFrame:
    w = np.linalg.eigvalsh(store["rcov"])
    cond = w[:, -1] / np.maximum(w[:, 0], 1e-300)
    return pd.DataFrame([{
        "estimator": "subsampled",
        "min_eig_p05": float(np.quantile(w[:, 0], 0.05)),
        "min_eig_median": float(np.median(w[:, 0])),
        "cond_median": float(np.median(cond)),
        "cond_p95": float(np.quantile(cond, 0.95)),
        "pd_regularized_frac": float(store["floored_frac"]),
    }])


def save_store(store: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **store)


def load_store(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
