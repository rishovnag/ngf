#!/usr/bin/env python3
"""Export figure data (paper Figs. 1 and 3; velocity/COVID trajectory).

Usage: python scripts/export_figure_data.py [--tag main]

Fig. 1 (determinant along interpolation paths) is fully synthetic and
always exported. Fig. 3 data comes from results/synthetic/. The COVID
Grassmann-trajectory figure requires the main run + RCOV store.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.geometry import spd_geodesic
from ngf.config import load_config

PAPER = Path("paper")


def fig1():
    """det Sigma(t) along Euclidean vs AI vs LE interpolation between two
    equal-determinant covariances (the swelling effect)."""
    A = np.array([[2.0, 0.0], [0.0, 1.0]])
    th = np.pi / 3
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    B = R @ A @ R.T
    At, Bt = torch.as_tensor(A), torch.as_tensor(B)
    rows = []
    for t in np.linspace(0, 1, 51):
        rows.append({
            "t": t,
            "det_euclidean": np.linalg.det((1 - t) * A + t * B),
            "det_ai": float(torch.det(spd_geodesic(At, Bt, float(t), "AI"))),
            "det_le": float(torch.det(spd_geodesic(At, Bt, float(t), "LE"))),
        })
    pd.DataFrame(rows).to_csv(PAPER / "fig1_determinant_paths.csv", index=False)
    print("fig1_determinant_paths.csv written")


def fig3():
    src = Path("results/synthetic")
    if not src.exists():
        print("fig3: run scripts/run_synthetic.py first — skipped")
        return
    for f in src.glob("fig3a_seed*.csv"):
        (PAPER / f.name).write_bytes(f.read_bytes())
    s = src / "synthetic_summary.csv"
    if s.exists():
        (PAPER / "fig3b_summary.csv").write_bytes(s.read_bytes())
    print("fig3 data copied")


def covid_trajectory(tag):
    """Distance of the filtered subspace from its pre-crisis Frechet mean
    through Feb-Apr 2020 — requires main-run filtered states; exported by
    run_experiments in future versions. Placeholder note emitted."""
    f = Path("results") / tag / "readouts.csv"
    if not f.exists():
        print("covid trajectory: main run missing — skipped")
        return
    print("covid trajectory: use velocity series in results/"
          f"{tag} (full export TODO)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    PAPER.mkdir(exist_ok=True)
    fig1()
    fig3()
    covid_trajectory(args.tag)


if __name__ == "__main__":
    main()
