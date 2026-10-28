#!/usr/bin/env python3
"""Block-bootstrap inference for the factor-coherence AUC comparison
(paper Table VI): is the filtered subspace's stress information
significantly greater than the raw rolling-PCA and tracker subspaces'?

Recomputes the strictly causal projection residual a_t for the four
subspaces (NGF seed-mean filtered, raw per-block PCA, GROUSE, PETRELS;
tracker params from results/{tag}/summary.json), then bootstraps the
paired Mann-Whitney AUC differences on the test region with a circular
block bootstrap (same block length as the MCS design). Writes
results/{tag}/readout_inference.csv.

Usage: python scripts/readout_inference.py [--tag main_v3]
           [--n-boot 2000] [--block-len 25]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from ngf.baselines import _tracker_run
from ngf.config import load_config
from ngf.data import load_store, load_events, event_block_labels
from ngf.evaluation import projection_residual, roc_curve_np
from ngf.model import NGF, filter_series
from ngf.state import decompose
from ngf.train import prepare, splits


def mw_auc(s: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(s)
    s, y = s[m], y[m]
    r = rankdata(s)
    P, Nn = int(y.sum()), int((~y).sum())
    if P == 0 or Nn == 0:
        return np.nan
    return float((r[y].sum() - P * (P + 1) / 2) / (P * Nn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="YAML config override (e.g. configs/panel_b.yaml)")
    ap.add_argument("--tag", default="main_v3")
    ap.add_argument("--estimator", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--block-len", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["results_dir"]) / args.tag
    est = args.estimator or cfg["rcov_estimator"]
    store = load_store(cfg["rcov_store"])
    Sig_np = store[est]
    T, N, _ = Sig_np.shape
    _, va_end = splits(T, cfg)
    Sig, exog = prepare(store, cfg, est)

    # NGF seed-mean filtered subspace
    Us = []
    for pth in sorted(glob.glob(str(out_dir / "ngf_seed*.pth"))):
        model = NGF(N, cfg["k"], cfg).double()
        model.load_state_dict(torch.load(pth, map_location="cpu"))
        print(f"  filtering with {Path(pth).name}...")
        with torch.no_grad():
            res = filter_series(model, Sig, exog, cfg, horizons=(1,))
        Us.append(res["U_filtered"].numpy())
    U_filt = np.mean(np.stack(Us), axis=0)

    with open(out_dir / "summary.json") as f:
        params = json.load(f)["tracker_params"]
    obs = decompose(torch.as_tensor(Sig_np, dtype=torch.float64), cfg["k"])
    R_blocks = np.stack([np.linalg.cholesky(
        Sig_np[t] + 1e-12 * np.eye(N)) for t in range(2, T)])
    nseq = len(R_blocks)
    _, U_g = _tracker_run(Sig_np, cfg["k"], "grouse", params["GROUSE"],
                          cfg["ewma_lambda"], (1,), collect_subspaces=True)
    _, U_p = _tracker_run(Sig_np, cfg["k"], "petrels", params["PETRELS"],
                          cfg["ewma_lambda"], (1,), collect_subspaces=True)
    seqs = {"NGF filtered": U_filt,
            "Raw rolling PCA": obs.U[1: 1 + nseq].numpy(),
            "GROUSE": U_g[1: 1 + nseq],
            "PETRELS": U_p[1: 1 + nseq]}

    events = load_events(cfg["events_file"])
    labels_a = event_block_labels(store, events)[2:]
    a_full = {name: projection_residual(U, R_blocks)
              for name, U in seqs.items()}

    # Primary panel: test region (fully held out). Secondary panel:
    # validation+test. The projection-residual statistic has zero free
    # parameters — no threshold, calibration, or fitting — so its AUC on
    # the validation region is not tuned on that region. The residual
    # contamination (NGF early-stopped on validation QLIKE; tracker
    # hyperparameters validation-selected) is symmetric across all four
    # subspaces and is disclosed in the paper; test-only stays primary.
    tr_end, _ = splits(T, cfg)
    panels = {"test": slice(va_end - 2, nseq),
              "val+test": slice(tr_end - 2, nseq)}
    rng = np.random.RandomState(args.seed)
    rows = []
    for panel, sl in panels.items():
        y = labels_a[sl].astype(bool)
        onsets = int((np.diff(y.astype(int), prepend=0) == 1).sum())
        print(f"── panel {panel}: {y.sum()} labeled blocks, "
              f"{onsets} event episodes ──")
        scores = {name: -a[sl] for name, a in a_full.items()}
        for name, s in scores.items():
            _, _, auc = roc_curve_np(s, labels_a[sl])
            rows.append({"panel": panel, "comparison": f"AUC {name}",
                         "value": auc, "n_episodes": onsets})
        n, bl = len(y), args.block_len
        nb = int(np.ceil(n / bl))
        diffs = {m: [] for m in seqs if m != "NGF filtered"}
        for _ in range(args.n_boot):
            starts = rng.randint(0, n, nb)
            idx = ((starts[:, None] + np.arange(bl)).ravel() % n)[:n]
            yy = y[idx]
            if yy.sum() == 0 or (~yy).sum() == 0:
                continue
            base = mw_auc(scores["NGF filtered"][idx], yy)
            for m in diffs:
                diffs[m].append(base - mw_auc(scores[m][idx], yy))
        for m, d in diffs.items():
            d = np.array(d)
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"panel": panel,
                         "comparison": f"AUC(NGF) - AUC({m})",
                         "value": float(d.mean()),
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "p_one_sided": float(np.mean(d <= 0)),
                         "n_episodes": onsets})
            print(f"  AUC(NGF) - AUC({m}): {d.mean():+.4f} "
                  f"[{lo:+.4f}, {hi:+.4f}]  P(<=0)={np.mean(d <= 0):.4f}")
    pd.DataFrame(rows).to_csv(out_dir / "readout_inference.csv", index=False)
    print(f"-> {out_dir / 'readout_inference.csv'}")


if __name__ == "__main__":
    main()
