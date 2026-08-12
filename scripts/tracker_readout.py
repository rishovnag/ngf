#!/usr/bin/env python3
"""Projection-residual readout on a tracker's subspace (paper Table VI,
third row): does the learned filter's subspace carry more stress
information than a hand-specified tracker's, even where their forecast
QLIKEs tie?

Re-runs the selected tracker (param from results/{tag}/summary.json)
with subspace collection, computes the strictly causal projection
residual a_t under the identical convention as the filtered and raw
subspaces, and appends/updates the AUC rows in results/{tag}/readouts.csv.

Usage: python scripts/tracker_readout.py [--tag main_v3]
           [--method petrels] [--param P (override; else summary.json)]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ngf.baselines import _tracker_run
from ngf.config import load_config
from ngf.data import load_store, load_events, event_block_labels
from ngf.evaluation import projection_residual, roc_curve_np
from ngf.train import splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="YAML config override (e.g. configs/panel_b.yaml)")
    ap.add_argument("--tag", default="main_v3")
    ap.add_argument("--method", default="petrels",
                    choices=["petrels", "grouse"])
    ap.add_argument("--param", type=float, default=None)
    ap.add_argument("--estimator", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["results_dir"]) / args.tag
    est = args.estimator or cfg["rcov_estimator"]
    param = args.param
    if param is None:
        with open(out_dir / "summary.json") as f:
            param = json.load(f)["tracker_params"][args.method.upper()]

    store = load_store(cfg["rcov_store"])
    Sig = store[est]
    T, N, _ = Sig.shape
    _, va_end = splits(T, cfg)
    _, U_hist = _tracker_run(Sig, cfg["k"], args.method, param,
                             cfg["ewma_lambda"], (1,),
                             collect_subspaces=True)

    events = load_events(cfg["events_file"])
    labels_full = event_block_labels(store, events)
    # identical convention to run_experiments.py: R_blocks[j] is the
    # Cholesky factor of block j+2; the subspace used for a_t at index i
    # must be the one known after block i+1 -> U_hist[1 : ...]
    R_blocks = np.stack([np.linalg.cholesky(
        Sig[t] + 1e-12 * np.eye(N)) for t in range(2, T)])
    n_seq = len(R_blocks)                  # matches len(U_filt) in driver
    a_t = projection_residual(U_hist[1: 1 + n_seq], R_blocks)
    labels_a = labels_full[2:]
    test_sl = slice(va_end - 2, len(a_t))
    _, _, auc_resid = roc_curve_np(a_t[test_sl], labels_a[test_sl])
    _, _, auc_coher = roc_curve_np(-a_t[test_sl], labels_a[test_sl])
    name = args.method.upper()
    new_rows = [
        {"statistic": f"Projection-residual ROC AUC ({name}, as defined)",
         "auc": auc_resid},
        {"statistic": f"Factor-coherence ROC AUC ({name}, inverted)",
         "auc": auc_coher},
    ]
    print(f"{name} (param={param}): AUC as-defined {auc_resid:.4f}, "
          f"inverted {auc_coher:.4f}")

    f = out_dir / "readouts.csv"
    df = pd.read_csv(f)
    df = df[~df["statistic"].isin([r["statistic"] for r in new_rows])]
    df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    df.to_csv(f, index=False)
    print(f"-> updated {f}")


if __name__ == "__main__":
    main()
