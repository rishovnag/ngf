#!/usr/bin/env python3
"""Synthetic validation (paper Sec. VI-A / Fig. 3). Gated in CI: real-data
training presumes these checks pass.

Usage: python scripts/run_synthetic.py [--seeds 0 1 2] [--no-train]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ngf.config import load_config
from ngf.synthetic import run_synthetic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--no-train", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out_dir = Path(cfg["results_dir"]) / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in args.seeds:
        print(f"── synthetic seed {s} ──")
        r = run_synthetic(cfg, seed=s, train=not args.no_train)
        print(f"  subspace err: obs {r['err_obs_mean']:.4f} | "
              f"untrained filter {r['err_untrained_mean']:.4f}"
              + (f" | trained {r['err_trained_mean']:.4f}" if not args.no_train else ""))
        if not args.no_train:
            print(f"  QLIKE: untrained {r['qlike_untrained']:.4f} -> trained "
                  f"{r['qlike_trained']:.4f} (floor {r['qlike_floor']:.4f}) | "
                  f"all forecasts PD: {r['all_forecasts_pd']}")
        # Fig. 3a data
        pd.DataFrame({"t": np.arange(len(r["err_obs"])),
                      "err_obs": r["err_obs"],
                      "err_untrained": np.concatenate(
                          [[np.nan], r["err_untrained"]])[:len(r["err_obs"])],
                      }).to_csv(out_dir / f"fig3a_seed{s}.csv", index=False)
        rows.append({k: v for k, v in r.items()
                     if isinstance(v, (int, float, bool))} | {"seed": s})
        assert r["err_untrained_mean"] < r["err_obs_mean"], \
            "untrained filter must smooth observation noise (Fig. 3a claim)"
    pd.DataFrame(rows).to_csv(out_dir / "synthetic_summary.csv", index=False)
    with open(out_dir / "synthetic_summary.json", "w") as f:
        json.dump(rows, f, indent=2, default=float)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
