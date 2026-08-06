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

MODEL_ORDER = ["EWMA", "DCC-GARCH", "DCC-NL", "HAR-DRD", "Ledoit-Wolf",
               "Geodesic RW/drift", "GROUSE", "PETRELS",
               "Euclidean vech-GRU", "NGF"]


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
    """MCS p-values per model per sub-period (paper Table III revision:
    'eliminated at p = 0.04' and 'at p = 0.001' are different facts).
    Survivors (p >= alpha) are bolded in the .tex output."""
    f = RESULTS / tag / "mcs_subperiods.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    rows = []
    for m in [m for m in MODEL_ORDER
              if m in df["model"].values]:
        row = {"Model": m}
        for sp, g in df.groupby("subperiod"):
            sub = g[g["model"] == m]
            if not len(sub):
                row[f"Sub-period {sp}"] = "NOT RUN"
                continue
            p, surv = float(sub["mcs_p"].iloc[0]), bool(sub["in_mcs"].iloc[0])
            cell = f"{p:.3f}"
            row[f"Sub-period {sp}"] = (r"\textbf{" + cell + "}"
                                       if surv else cell)
        rows.append(row)
    return pd.DataFrame(rows)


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
    """Main-text readout table (revision): the 2x2 projection-residual
    AUC — {filtered, raw rolling PCA} x {as defined, inverted}. The CUSUM
    detection rows move to the supplement (table_svi_cusum): with three
    test-region event episodes they are an anecdote, not a statistic."""
    f = RESULTS / tag / "readouts.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    auc = df[df["statistic"].str.contains("AUC", na=False)]
    if not len(auc):
        return None

    def _get(pat):
        sub = auc[auc["statistic"].str.contains(pat, regex=False)]
        return f"{float(sub['auc'].iloc[0]):.3f}" if len(sub) else None

    rows = [
        {"Subspace": "NGF filtered",
         "As defined (a_t)": _get("AUC (as defined)"),
         "Inverted (-a_t)": _get("(inverted residual)")},
        {"Subspace": "Raw rolling PCA",
         "As defined (a_t)": _get("(raw PCA, as defined)"),
         "Inverted (-a_t)": _get("(raw PCA, inverted)")},
        {"Subspace": "GROUSE tracked",
         "As defined (a_t)": _get("(GROUSE, as defined)"),
         "Inverted (-a_t)": _get("(GROUSE, inverted)")},
        {"Subspace": "PETRELS tracked",
         "As defined (a_t)": _get("(PETRELS, as defined)"),
         "Inverted (-a_t)": _get("(PETRELS, inverted)")},
    ]
    # tracker rows appear only once scripts/tracker_readout.py has run
    rows = [r for r in rows if r["As defined (a_t)"] is not None]
    return pd.DataFrame(rows)


def table_svi_cusum(tag):
    """Supplement S-VI: structural-break detection (moved from the main
    text in revision; n = 3 test episodes)."""
    f = RESULTS / tag / "readouts.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    cus = df[df["statistic"].str.contains("CUSUM", na=False)]
    return cus if len(cus) else None


def table_floor(tag, estimator="subsampled"):
    """Representation-floor diagnostic (paper Table tab:floor, Eq.
    (floor); produced by scripts/compute_repr_floor.py). Three rows per
    the manuscript: oracle floor F_k, the compressed-EWMA frontier
    Pi_k(EWMA) at h=1, and the DM statistic of NGF against each
    Pi_k(EWMA) with significance stars. Fixed two-decimal formatting."""
    f = RESULTS / "diagnostics" / "repr_floor.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df = df[df["estimator"] == estimator]
    orc = df[(df["region"] == "test") & (df["k"] > 0)] \
        .set_index("k")["floor_qlike"]
    comp = df[df["region"] == "EWMA_h1_compressed"].set_index("k")
    if not len(orc):
        return None
    r1 = {"": "Oracle floor F_k"}
    r2 = {"": "Pi_k(EWMA)"}
    r3 = {"": "DM, NGF vs Pi_k(EWMA)"}
    for k in sorted(orc.index):
        col = f"k = {k}"
        r1[col] = f"{orc[k]:.2f}"
        if k in comp.index:
            r2[col] = f"{comp.loc[k, 'floor_qlike']:.2f}"
            st = comp.loc[k].get("dm_vs_ngf_stat", np.nan)
            pv = comp.loc[k].get("dm_vs_ngf_p", np.nan)
            r3[col] = (f"{st:+.2f}{_stars(pv)}"
                       if np.isfinite(st) else "NOT RUN")
        else:
            r2[col] = r3[col] = "NOT RUN"
    return pd.DataFrame([r1, r2, r3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--mcs-pvalues", action="store_true", default=True,
                    help="(default on) Table III reports per-model MCS "
                         "p-values per sub-period rather than only the "
                         "surviving set")
    args = ap.parse_args()
    PAPER.mkdir(exist_ok=True)
    builders = {"table_i": table_i, "table_ii": table_ii,
                "table_iii": table_iii, "table_iv": table_iv,
                "table_v": table_v, "table_vi": table_vi,
                "table_svi_cusum": table_svi_cusum,
                "table_floor": table_floor}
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
