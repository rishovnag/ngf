#!/usr/bin/env python3
"""Zero-parameter combination controls (referee-requested, post hoc).

Forward passes on the released store; no estimation beyond a validation
grid search over a single weight (and a single second forgetting factor
for the two-timescale EWMA). Three controls at h = 1 and h = 5:

  1. Pi_k(EWMA) + EWMA : H = (1-b) Sigma(Pi_3(EWMA_t)) + b EWMA_t.
     If this reaches the NGF-FC level, the learned filter is not needed
     as a combination partner.
  2. Two-timescale EWMA : H = (1-b) EWMA(lam2)_t + b EWMA(0.94)_t,
     lam2 on a grid.
  3. Diurnally adjusted EWMA : block-phase factors s_b (ratio of mean
     trace in block position b to the overall mean, training region),
     EWMA run on Sigma_t / s_{b(t)}, forecast rescaled by s_{b(t+h)}.

Weights/lambdas are selected on the validation region by mean QLIKE.
Writes results/zero_param_controls/zero_param_controls.csv and the
per-block test loss series of each selected control, and prints DM
statistics against EWMA(0.94) and against NGF-FC (joint) and the frozen
recipe from their released loss series.  Run from the repository root.
"""
import os
import numpy as np
import pandas as pd
from math import erf, sqrt

STORE = "results/rcov_store.npz"
OUT = "results/zero_param_controls"
FC = {"NGF-FC": "ngf2/results/fc_main/qlike_NGF-FC_h%d.csv",
      "NGF-FC (frozen)": "ngf2/results/fc_frozen/qlike_NGF-FC_h%d.csv"}
K = 3


def qlike(H, X):
    N = H.shape[-1]
    Hs = np.linalg.solve(H, X)
    return (np.trace(Hs, axis1=1, axis2=2)
            - (np.linalg.slogdet(X)[1] - np.linalg.slogdet(H)[1]) - N)


def dm(a, b, h):
    d = a - b
    d = d[np.isfinite(d)]
    T = len(d)
    dbar = d.mean()
    L = max(h - 1, 1)
    var = np.mean((d - dbar) ** 2)
    for l in range(1, L + 1):
        var += 2 * (1 - l / (L + 1)) * np.mean((d[l:] - dbar) * (d[:-l] - dbar))
    stat = dbar / np.sqrt(var / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = 2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2))))
    return stat, p


def ewma_path(S, lam):
    """A_t = lam A_{t-1} + (1-lam) S_t, recursion of ngf/baselines.py; the
    forecast for t+h is A_t (flat term structure)."""
    T = len(S)
    A = np.empty_like(S)
    a = S[0].copy()
    for t in range(T):
        a = lam * a + (1 - lam) * S[t]
        A[t] = a
    return A


def pi_k(H, k):
    """Rank-k factor map: top-k eigenpairs plus residual diagonal."""
    w, V = np.linalg.eigh(H)
    w = w[:, ::-1]
    V = V[:, :, ::-1]
    low = np.einsum("tik,tk,tjk->tij", V[:, :, :k], w[:, :k], V[:, :, :k])
    resid = np.maximum(np.einsum("tii->ti", H - low), 1e-10)
    out = low.copy()
    idx = np.arange(H.shape[-1])
    out[:, idx, idx] += resid
    return out


def losses_from_path(A, S, h):
    """Loss series on the full index for forecasts F[t+h] = A[t]."""
    T = len(S)
    L = np.full(T, np.nan)
    L[h:] = qlike(A[:T - h], S[h:])
    return L


def main():
    z = np.load(STORE)
    S = z["subsampled"]
    block_id = z["block_id"]
    T = len(S)
    tr, va = int(T * 0.6), int(T * 0.8)
    val, test = np.arange(tr, va), np.arange(va, T)
    betas = np.round(np.arange(0.0, 1.0001, 0.025), 3)
    os.makedirs(OUT, exist_ok=True)
    A94 = ewma_path(S, 0.94)
    rows, series = [], {}
    for h in (1, 5):
        ew = losses_from_path(A94, S, h)
        refs = {name: pd.read_csv(path % h)["qlike"].to_numpy() for name, path in FC.items()}

        def record(name, path_fn, grid, extra=None):
            best = None
            for g in grid:
                A = path_fn(g)
                L = losses_from_path(A, S, h)
                v = np.nanmean(L[val])
                if best is None or v < best[0]:
                    best = (v, g, L)
            v, g, L = best
            rec = {"horizon": h, "control": name, "selected": str(g),
                   "val_qlike": v, "test_qlike": np.nanmean(L[test]),
                   "ewma_test_qlike": np.nanmean(ew[test])}
            s, p = dm(L[test], ew[test], h)
            rec.update({"dm_vs_ewma": s, "p_vs_ewma": p})
            for rname, rl in refs.items():
                s, p = dm(L[test], rl, h)
                key = rname.replace(" ", "_").replace("(", "").replace(")", "")
                rec.update({f"dm_vs_{key}": s, f"p_vs_{key}": p})
            rows.append(rec)
            series[f"h{h}_{name}"] = L[test]
            print(f"h={h} {name}: selected={g} val={v:.4f} test={rec['test_qlike']:.4f} "
                  f"| DM vs EWMA {rec['dm_vs_ewma']:+.2f} (p={rec['p_vs_ewma']:.4f}) "
                  f"| DM vs NGF-FC {rec['dm_vs_NGF-FC']:+.2f} (p={rec['p_vs_NGF-FC']:.4f}) "
                  f"| DM vs frozen {rec['dm_vs_NGF-FC_frozen']:+.2f} (p={rec['p_vs_NGF-FC_frozen']:.4f})",
                  flush=True)

        # 1. Pi_3(EWMA) blended with EWMA
        P3 = pi_k(A94, K)
        record("Pi3(EWMA)+EWMA", lambda b: (1 - b) * P3 + b * A94, betas)
        # 2. two-timescale EWMA: lam2 grid x beta grid
        grid2 = [(lam2, b) for lam2 in (0.80, 0.85, 0.90, 0.97, 0.98, 0.99) for b in betas]
        cache = {}

        def two_scale(g):
            lam2, b = g
            if lam2 not in cache:
                cache[lam2] = ewma_path(S, lam2)
            return (1 - b) * cache[lam2] + b * A94
        record("EWMA(lam2)+EWMA", two_scale, grid2)
        # 3. diurnally adjusted EWMA (phase factors from the training region)
        tr_mask = np.arange(T) < tr
        tot = np.trace(S, axis1=1, axis2=2)
        s_b = np.array([tot[tr_mask & (block_id == b)].mean() for b in range(5)])
        s_b = s_b / tot[tr_mask].mean()
        fac = s_b[block_id]

        def diurnal(lam):
            A = ewma_path(S / fac[:, None, None], lam)
            # forecast for t+h is A_t scaled by the phase factor of block t+h
            F = np.empty_like(A)
            F[:T - h] = A[:T - h] * fac[h:, None, None]
            F[T - h:] = A[T - h:]
            return F
        record("diurnal EWMA", diurnal, [0.90, 0.92, 0.94, 0.95, 0.96, 0.97])
        print("phase factors s_b:", np.round(s_b, 3), flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/zero_param_controls.csv", index=False)
    df = pd.DataFrame(series)
    df.insert(0, "t", test)
    df.to_csv(f"{OUT}/zero_param_control_losses.csv", index=False)
    print(f"-> {OUT}/zero_param_controls.csv")


if __name__ == "__main__":
    main()
