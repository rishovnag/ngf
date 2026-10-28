#!/usr/bin/env python3
"""Factorized ablations (paper Table IV), each a separate frozen config.

Usage:
    python scripts/run_ablations.py                 # all ablations
    python scripts/run_ablations.py --only k2 k4    # subset

Each ablation re-runs the main driver with its frozen YAML and a tag;
Table IV is compiled by make_tables.py from the per-tag results.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ABLATIONS = {
    "k2": "configs/ablations/k2.yaml",
    "k4": "configs/ablations/k4.yaml",
    "k5": "configs/ablations/k5.yaml",
    "k6": "configs/ablations/k6.yaml",
    "fixed_gain": "configs/ablations/fixed_gain.yaml",
    "kernel_target": "configs/ablations/kernel_target.yaml",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    args = ap.parse_args()
    names = args.only or list(ABLATIONS)
    for name in names:
        cfgp = ABLATIONS[name]
        cmd = [sys.executable, str(ROOT / "scripts/run_experiments.py"),
               "--config", str(ROOT / cfgp), "--tag", f"ablation_{name}"]
        if name == "kernel_target":
            cmd += ["--estimator", "kernel"]
        if args.seeds:
            cmd += ["--seeds", *map(str, args.seeds)]
        print(f"\n=== ablation: {name} ===")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
