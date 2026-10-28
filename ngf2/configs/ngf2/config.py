"""Configuration for the ngf2 (Phase 2) estimators.

Inherits every key of the v1 `ngf` package's DEFAULT_CONFIG (panel,
target construction, training recipe, inference design — all unchanged,
deliberately: the v2 evaluation protocol is pre-registered as *identical*
to v1's) and adds the v2-specific keys below. As in v1, every experiment
writes a snapshot of its resolved config next to its results.

Paths note: this repository nests inside the v1 repository. The frozen
RCOV stores and v1 results live one level up; the defaults below point
there ("../results/...").
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

from ngf.config import DEFAULT_CONFIG as _V1_DEFAULTS

V2_DEFAULTS: dict = {
    # ── Variant selection ────────────────────────────────────────────────
    # "fc"   : full-cone fusion (headline, pre-registered)
    # "br"   : banded residual correction on the factored forecast
    # "fcbr" : both (fusion output + banded correction)
    "variant": "fc",

    # ── Full-cone anchor (trained smoother in the uncompressed cone) ─────
    # "linear" nests RiskMetrics EWMA exactly (Prop. 1 of the v2 paper);
    # "log" is the Log-Euclidean variant (ablation axis).
    "anchor_space": "linear",
    "anchor_gamma_init": 0.06,           # = 1 - 0.94: RiskMetrics at init
    "anchor_gamma_learnable": True,

    # ── Fusion gain beta ─────────────────────────────────────────────────
    # "linear" fuses H = (1-b) Sigma(s_pred) + b A in the cone (convex
    # combination of PD matrices — PD by construction); "log" fuses on
    # the LE geodesic. Zero-initialized head => beta = 1/2 untrained.
    "fuse_space": "linear",
    "beta_clamp": [0.02, 0.98],
    "beta_hidden": 32,

    # ── Base (v1 NGF) handling ───────────────────────────────────────────
    # If base_checkpoint_dir is set, per-seed v1 weights
    # {dir}/ngf_seed{s}.pth are loaded before fusion training; with
    # freeze_base=True only the anchor/gain/band parameters train
    # (two-stage recipe). freeze_base=False trains everything jointly.
    "base_checkpoint_dir": None,         # e.g. "../results/main_v2"
    "freeze_base": False,

    # ── Banded / sector-block residual correction ────────────────────────
    "band_enabled": False,               # forced True for variants br/fcbr
    "band_mode": "sector",               # "sector" | "bandwidth"
    "bandwidth": 3,                      # used when band_mode = "bandwidth"
    # Sector labels aligned to the v1 stock_list ordering (5 groups:
    # financials, IT, energy/materials, consumer, auto/industrial).
    "sector_labels": [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
    "band_rho": 0.9,                     # Gershgorin damping margin in (0,1)
    "band_gamma_init": 0.06,             # residual EWMA gain at init
    "band_scale_learnable": True,        # learnable amplitude c (softplus)

    # ── Paths (nested-repo defaults) ─────────────────────────────────────
    "results_dir": "results",
    "rcov_store": "../results/rcov_store.npz",
    "events_file": "../events/registry.yaml",
    "v1_results_dir": "../results",      # frozen v1 loss series / checkpoints
}

DEFAULT_CONFIG: dict = {**copy.deepcopy(_V1_DEFAULTS), **V2_DEFAULTS}


def load_config(overrides_path: str | None = None, **kw) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if overrides_path:
        with open(overrides_path) as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update(kw)
    if cfg["variant"] in ("br", "fcbr"):
        cfg["band_enabled"] = True
    return cfg


def save_config_snapshot(cfg: dict, out_dir: str, tag: str = "config") -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(out_dir, f"{tag}_snapshot.json"), "w") as f:
        json.dump({k: v for k, v in cfg.items()}, f, indent=2, default=str)
