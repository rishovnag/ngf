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
    # Recipe v2 (documented in README): the v1 recipe (lr 1e-3, clip 5.0,
    # patience 10) left 2/5 seeds effectively untrained on the real panel.
    "seq_len": 64,                     # truncated BPTT window (blocks)
    "batch_size": 16,                  # sequences per batch
    "lr": 3e-4,
    "warmup_epochs": 5,                # linear LR warmup
    "lr_plateau_factor": 0.5,          # ReduceLROnPlateau on val QLIKE
    "lr_plateau_patience": 4,
    "lr_min": 1e-5,
    "weight_decay": 1e-5,
    "epochs": 80,
    "grad_clip_norm": 1.0,
    "early_stopping_patience": 15,
    "feature_norm": True,              # LayerNorm on phi_t before the GRU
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
    # CUSUM (kappa, h) are calibrated on the VALIDATION region only via a
    # grid sweep (max detection s.t. false-alarm cap), then frozen for test.
    "cusum_kappa_grid": [0.25, 0.5, 1.0, 1.5],
    "cusum_h_grid": [1.0, 2.0, 4.0, 6.0, 8.0],
    "cusum_fa_cap_per_1k": 20.0,       # max false alarms/1k allowed at calibration
    "velocity_baseline_window": 25,    # rolling-PCA comparison window (blocks)

    # ── Baselines ────────────────────────────────────────────────────────
    "ewma_lambda": 0.94,
    "har_lags": [1, 5, 25],            # block, day, week (in blocks)
    "lw_window": 125,                  # trailing blocks for Ledoit–Wolf
    "vech_coords": "logchol",          # "logchol" (fair control) | "raw" (appendix)
    "drift_rho": 0.5,                  # geodesic drift shrink (damped over h)
    # Revision baselines (paper Sec. VI-D vii-viii). Tracker
    # hyperparameters are selected on the validation region only.
    # Grids widened in revision until the validation optimum is interior.
    # GROUSE's rotation angle is theta = eta * ||r|| * ||p||; at RCOV
    # scale (block covariances ~1e-4) the pseudo-observation norms are
    # tiny, so useful eta values are O(1e2) — the log grid below has its
    # validation optimum at 300 with both neighbors worse. PETRELS
    # selects 0.995 with headroom on both sides.
    "grouse_param_grid": [0.01, 0.1, 1.0, 10.0, 100.0, 300.0,
                          1000.0, 3000.0],
    "petrels_param_grid": [0.90, 0.95, 0.98, 0.995, 0.998, 0.999],
    # SPD-SRU manifold-deep-learning baseline (Chakraborty et al. class):
    # deliberately parsimonious per that literature; trained on the same
    # recipe/loss as the other learned models.
    "spdsru_channels": 8,
    "spdsru_scales": 4,
    "spdsru_steps_per_epoch": 4,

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
