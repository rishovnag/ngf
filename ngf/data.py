"""Data pipeline: minute-bar OHLCV panel -> per-block realized covariance.

Inputs:  {data_dir}/{SYMBOL}_minute.csv with columns
         date (%Y-%m-%d %H:%M:%S), open, high, low, close, volume.

Outputs: an RCOV store (npz) holding, per 75-minute intraday block,
         - subsampled RCOV (5-minute grid averaged over grid offsets)   [primary]
         - multivariate realized kernel (Parzen)                         [robustness]
         - 1-minute-grid RCOV                                            [diagnostic]
         plus session dates, block indices, exogenous features, and a
         conditioning report (min eigenvalue / condition number per proxy).

Also implements the corporate-action audit: every overnight log-return
with magnitude exceeding `overnight_jump_flag` is flagged and matched
against round split ratios; the audit table is written alongside the
store (paper Sec. VI-B).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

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
# Realized covariance estimators (per block)
# ═══════════════════════════════════════════════════════════════════════════

def rcov_subsampled(logp: np.ndarray, grid: int) -> np.ndarray:
    """Subsampled RCOV: average over `grid` offset grids of `grid`-minute
    returns. logp: (m+1, N) log-prices at 1-minute marks within the block."""
    m1, N = logp.shape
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


def rcov_onemin(logp: np.ndarray) -> np.ndarray:
    r = np.diff(logp, axis=0)
    return r.T @ r


def _parzen(x: np.ndarray) -> np.ndarray:
    w = np.zeros_like(x)
    a = (x >= 0) & (x <= 0.5)
    b = (x > 0.5) & (x <= 1.0)
    w[a] = 1 - 6 * x[a] ** 2 + 6 * x[a] ** 3
    w[b] = 2 * (1 - x[b]) ** 3
    return w


def rcov_kernel(logp: np.ndarray, bandwidth="auto") -> np.ndarray:
    """Multivariate realized kernel with Parzen weights (PSD by
    construction; Barndorff-Nielsen et al. 2011)."""
    r = np.diff(logp, axis=0)
    n = len(r)
    H = max(1, int(round(n ** 0.6))) if bandwidth == "auto" else int(bandwidth)
    H = min(H, n - 1)
    G0 = r.T @ r
    out = G0.copy()
    for h in range(1, H + 1):
        w = _parzen(np.array([h / (H + 1)]))[0]
        Gh = r[h:].T @ r[:-h]
        out += w * (Gh + Gh.T)
    return out


def ensure_pd(S: np.ndarray, floor_frac: float = 1e-8):
    """Regularize a proxy to PD by flooring eigenvalues at
    floor_frac * mean eigenvalue. Returns (S_pd, was_regularized).
    This touches *proxies only* — model forecasts are PD by construction."""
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
    compute all three RCOV estimators per block."""
    if panel is None:
        panel = load_minute_panel(cfg)
    N = panel.shape[1]
    B = cfg["blocks_per_session"]

    sess_dates, block_ids, ts_end = [], [], []
    subs, kern, onem, brets = [], [], [], []
    reg_count = {"subsampled": 0, "kernel": 0, "onemin": 0}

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
            S_sub = rcov_subsampled(seg, cfg["grid_minutes"])
            S_ker = rcov_kernel(seg, cfg["kernel_bandwidth"])
            S_one = rcov_onemin(seg)
            S_sub, r1 = ensure_pd(S_sub)
            S_ker, r2 = ensure_pd(S_ker)
            S_one, r3 = ensure_pd(S_one)
            reg_count["subsampled"] += r1
            reg_count["kernel"] += r2
            reg_count["onemin"] += r3
            subs.append(S_sub); kern.append(S_ker); onem.append(S_one)
            brets.append(seg[-1] - seg[0])        # block log-return (N,)
            sess_dates.append(str(d)); block_ids.append(b)
            ts_end.append(str(chunk.index[edges[b + 1]]))

    store = {
        "subsampled": np.stack(subs), "kernel": np.stack(kern),
        "onemin": np.stack(onem), "block_ret": np.stack(brets),
        "session_date": np.array(sess_dates), "block_id": np.array(block_ids),
        "ts_end": np.array(ts_end), "symbols": np.array(list(panel.columns)),
        "reg_frac": np.array([reg_count[k] / max(len(subs), 1)
                              for k in ("subsampled", "kernel", "onemin")]),
    }
    store["exog"] = exogenous_features(store, cfg)
    return store


def exogenous_features(store: dict, cfg: dict) -> np.ndarray:
    """x_t: realized-volatility ratio (fast/slow mean total variance),
    cross-sectional vol dispersion, calendar phase (sin, cos of block
    within session). Uses only information available at block t."""
    S = store["subsampled"]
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


def conditioning_report(store: dict) -> pd.DataFrame:
    rows = []
    for key in ("subsampled", "kernel", "onemin"):
        S = store[key]
        w = np.linalg.eigvalsh(S)
        rows.append({
            "estimator": key,
            "min_eig_p05": float(np.quantile(w[:, 0], 0.05)),
            "min_eig_median": float(np.median(w[:, 0])),
            "cond_median": float(np.median(w[:, -1] / np.maximum(w[:, 0], 1e-300))),
            "cond_p95": float(np.quantile(w[:, -1] / np.maximum(w[:, 0], 1e-300), 0.95)),
            "pd_regularized_frac": float(store["reg_frac"][
                ("subsampled", "kernel", "onemin").index(key)]),
        })
    return pd.DataFrame(rows)


def save_store(store: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **store)


def load_store(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ═══════════════════════════════════════════════════════════════════════════
# Event registry
# ═══════════════════════════════════════════════════════════════════════════

def load_events(path: str) -> pd.DataFrame:
    with open(path) as f:
        reg = yaml.safe_load(f)
    df = pd.DataFrame(reg["events"])
    df["date"] = pd.to_datetime(df["date"]).dt.date.astype(str)
    return df


def event_block_labels(store: dict, events: pd.DataFrame,
                       window_sessions: int = 1) -> np.ndarray:
    """Binary label per block: 1 if its session is within
    `window_sessions` sessions of a registered event date."""
    sessions = pd.unique(store["session_date"])
    sess_idx = {s: i for i, s in enumerate(sessions)}
    flagged = np.zeros(len(sessions), dtype=bool)
    for d in events["date"]:
        if d in sess_idx:
            i = sess_idx[d]
        else:  # nearest following session (event on holiday/weekend)
            later = [j for j, s in enumerate(sessions) if s >= d]
            if not later:
                continue
            i = later[0]
        lo, hi = max(0, i - window_sessions), min(len(sessions), i + window_sessions + 1)
        flagged[lo:hi] = True
    return np.array([flagged[sess_idx[s]] for s in store["session_date"]])
