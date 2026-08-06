#!/usr/bin/env python3
"""Build the RCOV store from the minute-bar panel.

Usage:
    python scripts/build_rcov.py [--config CONFIG.yaml] [--data-dir data]

Writes:
    results/rcov_store.npz     — all three estimators + metadata
    results/conditioning.csv   — min-eigenvalue / condition-number report
    results/audit.csv          — corporate-action audit table (Sec. VI-B)
    results/panel_summary.csv  — Table I inputs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ngf.config import load_config, save_config_snapshot
from ngf.data import (build_rcov_store, conditioning_report,
                      corporate_action_audit, load_minute_panel, save_store)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_dir:
        cfg["data_dir"] = args.data_dir

    print("Loading minute panel...")
    panel = load_minute_panel(cfg)
    print(f"  {panel.shape[0]:,} aligned minutes x {panel.shape[1]} symbols "
          f"({panel.index[0]} .. {panel.index[-1]})")

    print("Corporate-action audit...")
    audit = corporate_action_audit(panel, cfg)
    Path(cfg["results_dir"]).mkdir(parents=True, exist_ok=True)
    audit.to_csv(f"{cfg['results_dir']}/audit.csv", index=False)
    print(f"  {len(audit)} flagged overnight moves "
          f"({int(audit['looks_like_split'].sum()) if len(audit) else 0} "
          f"match round split ratios) -> results/audit.csv")

    print("Building RCOV store (subsampled / kernel / 1-min)...")
    store = build_rcov_store(cfg, panel)
    save_store(store, cfg["rcov_store"])
    T = len(store["subsampled"])
    n_sessions = len(pd.unique(store["session_date"]))
    print(f"  T = {T:,} blocks over {n_sessions:,} sessions -> {cfg['rcov_store']}")

    cond = conditioning_report(store)
    cond.to_csv(f"{cfg['results_dir']}/conditioning.csv", index=False)
    print(cond.to_string(index=False))

    pd.DataFrame([{
        "assets": len(store["symbols"]),
        "sample_start": str(pd.unique(store["session_date"])[0]),
        "sample_end": str(pd.unique(store["session_date"])[-1]),
        "trading_sessions": n_sessions,
        "blocks_per_session": cfg["blocks_per_session"],
        "total_observations": T,
        "primary_estimator": f"subsampled, {cfg['grid_minutes']}-min grid",
        "robustness_estimator": f"realized kernel ({cfg['kernel_type']})",
        "corporate_action_flags": len(audit),
    }]).to_csv(f"{cfg['results_dir']}/panel_summary.csv", index=False)
    save_config_snapshot(cfg, cfg["results_dir"], "rcov")
    print("Done.")


if __name__ == "__main__":
    main()
