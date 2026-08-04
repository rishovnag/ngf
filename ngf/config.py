"""Configuration for the Neural Geodesic Filter pipeline.

A single flat dict, optionally overridden by a YAML file (used for the
frozen ablation configurations in configs/ablations/). Every experiment
writes a snapshot of its resolved config next to its results so that
tables are always traceable to an exact configuration.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

DEFAULT_CONFIG: dict = {
    # ── Panel ────────────────────────────────────────────────────────────
    "stock_list": [
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK",   # Financials
        "TCS", "INFY", "HCLTECH",                        # IT
        "RELIANCE", "ONGC", "TATASTEEL",                 # Energy/Materials
        "HINDUNILVR", "ITC", "ASIANPAINT",               # Consumer
        "MARUTI", "LT",                                  # Auto/Industrial
    ],
    "data_dir": "data",                # {SYMBOL}_minute.csv
    "date_format": "%Y-%m-%d %H:%M:%S",
    "session_open": "09:15",
    "session_close": "15:30",
    "trim_auction_bars": 5,            # bars trimmed at each session boundary
    "min_bars_per_session": 300,       # sessions with fewer aligned bars are dropped

    # ── RCOV target construction ─────────────────────────────────────────
    "blocks_per_session": 5,           # 5 × 75-minute blocks
    "block_minutes": 75,
    "grid_minutes": 5,                 # subsampling grid
    "rcov_estimator": "subsampled",    # "subsampled" | "kernel" | "onemin"
    "kernel_type": "parzen",           # realized kernel (robustness target)
    "kernel_bandwidth": "auto",
    "overnight_jump_flag": 0.25,       # |overnight log-return| audit threshold

    # ── State space ──────────────────────────────────────────────────────
    "k": 3,                            # factor subspace rank (ablation axis 2..6)
    "eig_floor": 1e-10,                # floor before log of eigenvalues
    "resid_floor": 1e-10,              # floor before log of residual diagonal

    # ── Model ────────────────────────────────────────────────────────────
    "gru_hidden": 64,
    "gain_hidden": 32,
    "n_exog": 4,                       # exogenous market features x_t
    "gain_clamp": [0.02, 0.98],
    "fixed_gain": None,                # e.g. 0.3 for the fixed-gain ablation
    "spd_metric": "LE",                # "LE" | "AI" (ablation axis)

    # ── Training ─────────────────────────────────────────────────────────
    "seq_len": 64,                     # truncated BPTT window (blocks)
    "batch_size": 16,                  # sequences per batch
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "epochs": 60,
    "grad_clip_norm": 5.0,
    "early_stopping_patience": 10,
    "horizons": [1, 5],                # blocks ahead (1 block, 1 day)
    "seeds": [0, 1, 2, 3, 4],
    "train_split": 0.6,
    "val_split": 0.2,

    # ── Inference ────────────────────────────────────────────────────────
    "n_subperiods": 3,                 # chronological test sub-periods
    "mcs_alpha": 0.10,
    "mcs_bootstrap": 1000,
    "mcs_block_len": 25,               # circular block bootstrap block length
    "dm_hac_lag_rule": "h",            # NW truncation lag = horizon - 1 (min 1)

    # ── Readouts ─────────────────────────────────────────────────────────
    "cusum_kappa": 0.5,                # CUSUM drift allowance (in MAD units)
    "cusum_h": 8.0,                    # CUSUM alarm threshold (in MAD units)
    "velocity_baseline_window": 25,    # rolling-PCA comparison window (blocks)

    # ── Baselines ────────────────────────────────────────────────────────
    "ewma_lambda": 0.94,
    "har_lags": [1, 5, 25],            # block, day, week (in blocks)
    "lw_window": 125,                  # trailing blocks for Ledoit–Wolf
    "vech_gru_hidden": 96,             # parameter-matched to NGF (adjusted in code)

    # ── Paths ────────────────────────────────────────────────────────────
    "results_dir": "results",
    "rcov_store": "results/rcov_store.npz",
    "events_file": "events/registry.yaml",
    "device": "auto",
    "num_workers": 0,
}


def load_config(overrides_path: str | None = None, **kw) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if overrides_path:
        with open(overrides_path) as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update(kw)
    return cfg


def save_config_snapshot(cfg: dict, out_dir: str, tag: str = "config") -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(out_dir, f"{tag}_snapshot.json"), "w") as f:
        json.dump({k: v for k, v in cfg.items()}, f, indent=2, default=str)
