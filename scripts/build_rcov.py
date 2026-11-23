#!/usr/bin/env python3
"""Build the realized-covariance store of a panel from the minute bars.

    python scripts/build_rcov.py --config configs/panel_a.yaml [--data-dir data]

Writes, under the panel's results directory:
    rcov_store.npz       realized covariance, block returns, exogenous
                         features and calendar of every block (ngf.data)
    conditioning.csv     minimum eigenvalue and condition number of the
                         targets; share of blocks with a floored eigenvalue
    audit.csv            corporate-action audit of overnight moves
    panel_summary.csv    assets, sample, sessions, blocks
    rcov_snapshot.json   the configuration of the build

The minute bars are licensed and are not distributed; the stores are.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from ngf.config import load_config, save_config_snapshot
from ngf.data import (build_rcov_store, conditioning_report,
                      corporate_action_audit, load_minute_panel, save_store)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.data_dir:
        cfg["data_dir"] = args.data_dir
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)

    print("Loading the minute panel...")
    panel = load_minute_panel(cfg)
    print(f"  {panel.shape[0]:,} aligned minutes x {panel.shape[1]} symbols "
          f"({panel.index[0]} .. {panel.index[-1]})")

    audit = corporate_action_audit(panel, cfg)
    audit.to_csv(out / "audit.csv", index=False)
    print(f"  audit: {len(audit)} flagged overnight moves, "
          f"{int(audit['looks_like_split'].sum()) if len(audit) else 0} "
          "match a round ratio")

    print("Building the store...")
    store = build_rcov_store(cfg, panel)
    save_store(store, cfg["rcov_store"])
    T = len(store["rcov"])
    sessions = pd.unique(store["session_date"])
    print(f"  T = {T:,} blocks over {len(sessions):,} sessions "
          f"-> {cfg['rcov_store']}")

    cond = conditioning_report(store)
    cond.to_csv(out / "conditioning.csv", index=False)
    print(cond.to_string(index=False))

    pd.DataFrame([{
        "assets": len(store["symbols"]),
        "sample_start": str(sessions[0]),
        "sample_end": str(sessions[-1]),
        "trading_sessions": len(sessions),
        "blocks_per_session": cfg["blocks_per_session"],
        "total_observations": T,
        "estimator": f"subsampled, {cfg['grid_minutes']}-min grid",
        "corporate_action_flags": len(audit),
    }]).to_csv(out / "panel_summary.csv", index=False)
    save_config_snapshot(cfg, str(out), "rcov")


if __name__ == "__main__":
    main()
