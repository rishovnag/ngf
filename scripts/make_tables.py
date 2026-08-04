#!/usr/bin/env python3
"""Compile paper Tables I-VI from the results store into paper/.

Every '—' in the manuscript is filled from these CSVs; nothing is typed
by hand. Missing inputs render as 'NOT RUN' rather than failing, so the
tables always reflect exactly what has been computed.

Usage: python scripts/make_tables.py [--tag main]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

RESULTS = Path("results")
PAPER = Path("paper")

MODEL_ORDER = ["EWMA", "DCC-GARCH", "HAR-DRD", "Ledoit-Wolf",
               "Geodesic RW/drift", "Euclidean vech-GRU", "NGF"]


def _stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def table_i(tag):
    f = RESULTS / "panel_summary.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f).T.reset_index()
    df.columns = ["Field", "Value"]
    return df


def table_ii(tag):
    f = RESULTS / tag / "dm_tests.csv"
    if not f.exists():
        return None
    dm = pd.read_csv(f)
    rows = []
    for m in MODEL_ORDER:
        row = {"Model": m}
        for h, label in [(1, "h = 1 block"), (5, "h = 1 day")]:
            if m == "NGF":
                sub = dm[dm["horizon"] == h]
                row[label] = (f"{sub['mean_qlike_ngf'].iloc[0]:.4f}"
                              if len(sub) else "NOT RUN")
            else:
                sub = dm[(dm["model"] == m) & (dm["horizon"] == h)]
                row[label] = (f"{sub['mean_qlike_model'].iloc[0]:.4f}"
                              f"{_stars(sub['dm_p'].iloc[0])}"
                              if len(sub) else "NOT RUN")
        rows.append(row)
    return pd.DataFrame(rows)


def table_iii(tag):
    f = RESULTS / tag / "mcs_subperiods.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    rows = {}
    for sp, g in df.groupby("subperiod"):
        surv = g[g["in_mcs"]]["model"].tolist()
        rows[f"Sub-period {sp}"] = ", ".join(surv) if surv else "—"
    return pd.DataFrame([{"": "Surviving set", **rows}])


def table_iv(tag):
    rows = []
    main = RESULTS / tag / "dm_tests.csv"

    def ngf_qlike(path):
        if not path.exists():
            return None
        d = pd.read_csv(path)
        d = d[d["horizon"] == 1]
        return float(d["mean_qlike_ngf"].iloc[0]) if len(d) else None

    entries = [("NGF (LE, k = 3, learned gain)", main)]
    for ab, label in [("k2", "k = 2"), ("k4", "k = 4"), ("k5", "k = 5"),
                      ("k6", "k = 6"),
                      ("fixed_gain", "Fixed gain alpha = 0.3"),
                      ("kernel_target", "Kernel target")]:
        entries.append((label, RESULTS / f"ablation_{ab}" / "dm_tests.csv"))
    for label, path in entries:
        q = ngf_qlike(path)
        rows.append({"Configuration": label,
                     "QLIKE": f"{q:.4f}" if q is not None else "NOT RUN"})
    return pd.DataFrame(rows)


def table_v(tag):
    f = RESULTS / tag / "gmv.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df = df.set_index("model").reindex(
        [m for m in MODEL_ORDER if m in df["model"].values]).reset_index()
    return df.rename(columns={"model": "Model",
                              "realized_var_ann": "Realized variance (ann.)",
                              "mean_turnover": "Turnover"})


def table_vi(tag):
    f = RESULTS / tag / "readouts.csv"
    if not f.exists():
        return None
    return pd.read_csv(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    PAPER.mkdir(exist_ok=True)
    builders = {"table_i": table_i, "table_ii": table_ii,
                "table_iii": table_iii, "table_iv": table_iv,
                "table_v": table_v, "table_vi": table_vi}
    for name, fn in builders.items():
        df = fn(args.tag)
        if df is None:
            print(f"{name}: inputs missing — skipped")
            continue
        df.to_csv(PAPER / f"{name}.csv", index=False)
        with open(PAPER / f"{name}.tex", "w") as fh:
            fh.write(df.to_latex(index=False))
        print(f"{name}:")
        print(df.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
