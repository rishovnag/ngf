"""Configuration: one flat dictionary of defaults (Panel A, models fitted
to the original covariance), overridden by a YAML file.

A YAML file may name a parent with `extends: other.yaml` (resolved
relative to the file); the parent is loaded first and the file's own keys
override it. Every run writes the resolved configuration next to its
results (`config_snapshot.json`).
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

DEFAULT_CONFIG: dict = {
    # ── Panel and raw data ───────────────────────────────────────────────
    "stock_list": [
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK",   # financials
        "TCS", "INFY", "HCLTECH",                        # information technology
        "RELIANCE", "ONGC", "TATASTEEL",                 # energy and materials
        "HINDUNILVR", "ITC", "ASIANPAINT",               # consumer
        "MARUTI", "LT",                                  # automobiles and industrials
    ],
    "data_dir": "data",                # {SYMBOL}_minute.csv (not distributed)
    "date_format": "%Y-%m-%d %H:%M:%S",
    "trim_auction_bars": 5,            # minutes trimmed at each end of a session
    "min_bars_per_session": 300,       # sessions with fewer aligned minutes are dropped

    # ── Target: realized covariance of intraday blocks ───────────────────
    "blocks_per_session": 5,
    "grid_minutes": 5,                 # subsampling grid
    "overnight_jump_flag": 0.25,       # |overnight log return| flagged by the audit

    # ── Factor-subspace filter (NGF) ─────────────────────────────────────
    "k": 3,                            # rank of the factor subspace
    "eig_floor": 1e-10,                # floors before taking logarithms
    "resid_floor": 1e-10,
    "gru_hidden": 64,
    "gain_hidden": 32,
    "n_exog": 4,                       # exogenous features x_t
    "gain_clamp": [0.02, 0.98],

    # ── Fused filter (NGF-FC) ────────────────────────────────────────────
    "anchor_gamma_init": 0.06,         # smoothing rate at initialization (= 1 - 0.94)
    "beta_clamp": [0.02, 0.98],        # range of the weight on the smoother
    "beta_hidden": 32,
    # Frozen recipe: the filter is read from {base_checkpoint_dir}/
    # ngf_seed{s}.pth and held fixed; only the smoothing rate and the
    # weight network are estimated. Joint recipe: both keys at their
    # defaults.
    "freeze_base": False,
    "base_checkpoint_dir": None,

    # ── Estimation: one recipe for every estimated model ─────────────────
    "seq_len": 64,                     # window of truncated backpropagation (blocks)
    "batch_size": 16,                  # windows per batch
    "lr": 3e-4,
    "warmup_epochs": 5,                # linear warm-up of the learning rate
    "lr_plateau_factor": 0.5,          # reduction on a plateau of the validation loss
    "lr_plateau_patience": 4,
    "lr_min": 1e-5,
    "weight_decay": 1e-5,
    "epochs": 80,                      # limit; the seasonal configurations use 300
    "grad_clip_norm": 1.0,
    "early_stopping_patience": 15,
    "horizons": [1, 5],                # next block; same block of the next session
    "seeds": [0, 1, 2, 3, 4],
    "train_split": 0.6,
    "val_split": 0.2,

    # ── Intraday level factor ────────────────────────────────────────────
    # True: every model of the run is fitted to Sigma_t / s_{b(t)}, with the
    # block-position factors s_b from the training sample, and its
    # forecasts are returned to the original scale before they are scored
    # and stored (ngf.data.deseasonalize_store).
    "deseasonalize": False,

    # ── Benchmarks ───────────────────────────────────────────────────────
    "ewma_lambda": 0.94,
    "har_lags": [1, 5, 25],            # block, session, week (in blocks)
    "lw_window": 125,                  # trailing blocks of the shrinkage estimator
    # Tracker hyperparameters, selected on the validation sample. The
    # rotation angle of GROUSE is eta * ||r|| * ||p||, and at the scale of
    # block covariances (about 1e-4) useful step sizes are of order 1e2.
    "grouse_param_grid": [0.01, 0.1, 1.0, 10.0, 100.0, 300.0,
                          1000.0, 3000.0],
    "petrels_param_grid": [0.90, 0.95, 0.98, 0.995, 0.998, 0.999],
    "spdsru_channels": 8,
    "spdsru_scales": 4,

    # ── Inference ────────────────────────────────────────────────────────
    "n_subperiods": 3,                 # chronological sub-periods of the test sample
    "mcs_alpha": 0.10,
    "mcs_bootstrap": 1000,
    "mcs_block_len": 25,               # block length of the circular bootstrap

    # ── Paths ────────────────────────────────────────────────────────────
    "results_dir": "results/panelA",
    "rcov_store": "results/panelA/rcov_store.npz",
}


def _read_yaml(path: Path) -> dict:
    with open(path) as f:
        own = yaml.safe_load(f) or {}
    parent = own.pop("extends", None)
    if parent is None:
        return own
    return {**_read_yaml(path.parent / parent), **own}


def load_config(overrides_path: str | None = None, **kw) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if overrides_path:
        cfg.update(_read_yaml(Path(overrides_path)))
    cfg.update(kw)
    return cfg


def save_config_snapshot(cfg: dict, out_dir: str, tag: str = "config") -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(out_dir, f"{tag}_snapshot.json"), "w") as f:
        json.dump(dict(cfg), f, indent=2, default=str)
