#!/usr/bin/env python3
"""EWMA forgetting-factor sweep reported in Section 7.8 of the manuscript.

Reproduces the RiskMetrics benchmark from the released store with the same
recursion as ngf/baselines.py::ewma_forecast (flat term structure), sweeps
lambda over 0.80-0.995 in steps of 0.005, selects lambda on the validation
region (60/20/20 chronological split), and reports validation and test
QLIKE at h = 1 and h = 5.  Run from the repository root:

    python3 ngf2/scripts/ewma_lambda_sweep.py   (writes results/ewma_lambda/ewma_lambda_sweep.csv)

Checks: lambda = 0.94 reproduces 11.4523 (h=1) and 12.1034 (h=5) on the test
region, the values of Table 5.
"""
import os
import numpy as np
import pandas as pd

STORE = "results/rcov_store.npz"
OUT = "results/ewma_lambda/ewma_lambda_sweep.csv"


def qlike(H, X):
    N = H.shape[-1]
    Hs = np.linalg.solve(H, X)
    return (np.trace(Hs, axis1=1, axis2=2)
            - (np.linalg.slogdet(X)[1] - np.linalg.slogdet(H)[1]) - N)


def ewma_losses(S, lam, h):
    T = len(S)
    F = np.full_like(S, np.nan)
    A = S[0].copy()
    for t in range(T - 1):
        A = lam * A + (1 - lam) * S[t]
        if t + h < T:
            F[t + h] = A
    L = np.full(T, np.nan)
    L[h:] = qlike(F[h:], S[h:])
    return L


def main():
    z = np.load(STORE)
    S = z["subsampled"]
    T = len(S)
    tr, va = int(T * 0.6), int(T * 0.8)
    val, test = np.arange(tr, va), np.arange(va, T)
    rows = []
    for h in (1, 5):
        for lam in np.round(np.arange(0.80, 0.9951, 0.005), 3):
            L = ewma_losses(S, lam, h)
            rows.append({"horizon": h, "lambda": lam,
                         "val_qlike": np.nanmean(L[val]), "test_qlike": np.nanmean(L[test])})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    for h in (1, 5):
        d = df[df.horizon == h]
        best = d.loc[d.val_qlike.idxmin()]
        print(f"h={h}: lambda=0.94 test {d[d['lambda']==0.94].test_qlike.item():.4f}; "
              f"validation-selected lambda={best['lambda']:.3f} test {best.test_qlike:.4f}; "
              f"best test on grid {d.test_qlike.min():.4f} at lambda={d.loc[d.test_qlike.idxmin(),'lambda']:.3f}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
