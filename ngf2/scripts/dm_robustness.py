#!/usr/bin/env python3
"""Robustness of the headline Diebold-Mariano tests (Section 6.3 / 7.1).

(a) HAC truncation lag: the paper's rule max(h-1, 1), the Newey-West (1994)
    automatic lag floor(4 (T/100)^(2/9)) = 8 for T = 2,737, and fixed lags
    25 and 50 blocks.
(b) Per-seed tests: NGF-FC seed s against EWMA, from the per-seed loss
    series v2_qlike_h{h}_per_seed.npy, instead of the seed-mean series.
Writes results/dm_robustness/dm_robustness.csv.  Run from the repo root.
"""
import os
import numpy as np
import pandas as pd
from math import erf, sqrt

OUT = "results/dm_robustness"


def dm(a, b, h, L=None):
    d = a - b
    d = d[np.isfinite(d)]
    T = len(d)
    dbar = d.mean()
    L = max(h - 1, 1) if L is None else L
    var = np.mean((d - dbar) ** 2)
    for l in range(1, L + 1):
        var += 2 * (1 - l / (L + 1)) * np.mean((d[l:] - dbar) * (d[:-l] - dbar))
    stat = dbar / np.sqrt(var / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return stat, 2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2))))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for h in (1, 5):
        ew = pd.read_csv(f"results/main_v3/qlike_EWMA_h{h}.csv")["qlike"].to_numpy()
        T = len(ew)
        lags = {"paper max(h-1,1)": None, "NW1994 auto": int(np.floor(4 * (T / 100) ** (2 / 9))),
                "L=25": 25, "L=50": 50}
        for name, path in (("NGF-FC", f"ngf2/results/fc_main/qlike_NGF-FC_h{h}.csv"),
                           ("NGF-FC (frozen)", f"ngf2/results/fc_frozen/qlike_NGF-FC_h{h}.csv")):
            fc = pd.read_csv(path)["qlike"].to_numpy()
            for lname, L in lags.items():
                s, p = dm(fc, ew, h, L)
                rows.append({"horizon": h, "model": name, "series": "seed mean", "lag_rule": lname,
                             "lag": max(h - 1, 1) if L is None else L, "dm": s, "p": p})
        ps = np.load(f"ngf2/results/fc_main/v2_qlike_h{h}_per_seed.npy")
        for sd in range(ps.shape[0]):
            s, p = dm(ps[sd], ew, h)
            rows.append({"horizon": h, "model": "NGF-FC", "series": f"seed {sd}",
                         "lag_rule": "paper max(h-1,1)", "lag": max(h - 1, 1), "dm": s, "p": p})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/dm_robustness.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
