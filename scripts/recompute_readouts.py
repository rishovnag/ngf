#!/usr/bin/env python3
"""Recompute ONLY the readouts (CUSUM + projection-residual ROC) for a
finished run whose driver crashed after the forecast/DM/MCS/GMV stages.

Loads the saved per-seed weights from results/{tag}/ngf_seed*.pth,
re-runs the filter to reconstruct velocities and filtered subspaces, and
writes readouts.csv + summary.json. Everything else in results/{tag} is
left untouched.

Usage: python scripts/recompute_readouts.py [--tag main_v2]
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

from ngf.config import load_config
from ngf.data import load_store, load_events, event_block_labels
from ngf.evaluation import (calibrate_cusum, cusum_alarms, detection_metrics,
                            projection_residual, roc_curve_np)
from ngf.geometry import grassmann_dist
from ngf.model import NGF, filter_series
from ngf.state import decompose
from ngf.train import prepare, splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main_v2")
    ap.add_argument("--estimator", default=None)
    args = ap.parse_args()
    cfg = load_config()
    out_dir = Path(cfg["results_dir"]) / args.tag
    snap = out_dir / "config_snapshot.json"
    if snap.exists():
        with open(snap) as f:
            cfg.update(json.load(f))
    est = args.estimator or cfg["rcov_estimator"]

    store = load_store(cfg["rcov_store"])
    Sig_np = store[est]
    T, N, _ = Sig_np.shape
    tr_end, va_end = splits(T, cfg)
    Sig, exog = prepare(store, cfg, est)

    vel_by_seed, U_by_seed, seeds = [], [], []
    for pth in sorted(glob.glob(str(out_dir / "ngf_seed*.pth"))):
        seed = int(Path(pth).stem.replace("ngf_seed", ""))
        model = NGF(N, cfg["k"], cfg).double()
        model.load_state_dict(torch.load(pth, map_location="cpu"))
        print(f"  filtering with seed {seed} weights...")
        res = filter_series(model, Sig, exog, cfg, horizons=(1,))
        vel_by_seed.append(res["velocity"].numpy())
        U_by_seed.append(res["U_filtered"].numpy())
        seeds.append(seed)
    if not seeds:
        sys.exit(f"no ngf_seed*.pth found in {out_dir}")

    events = load_events(cfg["events_file"])
    labels_full = event_block_labels(store, events)
    labels = labels_full[1: T - 1]
    vel = np.mean(np.stack(vel_by_seed), axis=0)
    v_lo, v_hi = tr_end - 1, va_end - 1
    rows = []
    obs = decompose(torch.as_tensor(Sig_np, dtype=torch.float64), cfg["k"])
    v_raw = grassmann_dist(obs.U[1:], obs.U[:-1]).numpy()[1:]
    for name, series in [("NGF velocity + CUSUM", vel),
                         ("Rolling-PCA velocity + CUSUM", v_raw)]:
        kap, hthr, ctr, scl, val_m = calibrate_cusum(
            series[v_lo: v_hi], labels[v_lo: v_hi],
            cfg["cusum_kappa_grid"], cfg["cusum_h_grid"],
            cfg["cusum_fa_cap_per_1k"])
        alarms = cusum_alarms(series[v_hi:], kap, hthr,
                              center=ctr, scale=scl)
        met = detection_metrics(alarms, labels[v_hi:])
        rows.append({"statistic": name, "kappa": kap, "h": hthr,
                     "val_detection_rate": val_m["detection_rate"], **met})
    R_blocks = np.stack([np.linalg.cholesky(
        Sig_np[t] + 1e-12 * np.eye(N)) for t in range(2, T)])
    U_filt = np.mean(np.stack(U_by_seed), axis=0)
    a_t = projection_residual(U_filt, R_blocks)
    labels_a = labels_full[2:]
    test_sl = slice(va_end - 2, len(a_t))
    _, _, auc_resid = roc_curve_np(a_t[test_sl], labels_a[test_sl])
    _, _, auc_coher = roc_curve_np(-a_t[test_sl], labels_a[test_sl])
    # raw rolling-PCA comparison, same causality convention (paper
    # Table VI: filtered vs raw, both directions)
    U_raw = obs.U[1: 1 + len(U_filt)].numpy()
    a_raw = projection_residual(U_raw, R_blocks)
    _, _, auc_resid_raw = roc_curve_np(a_raw[test_sl], labels_a[test_sl])
    _, _, auc_coher_raw = roc_curve_np(-a_raw[test_sl], labels_a[test_sl])
    rows += [
        {"statistic": "Projection-residual ROC AUC (as defined)",
         "auc": auc_resid},
        {"statistic": "Factor-coherence ROC AUC (inverted residual)",
         "auc": auc_coher},
        {"statistic": "Projection-residual ROC AUC (raw PCA, as defined)",
         "auc": auc_resid_raw},
        {"statistic": "Factor-coherence ROC AUC (raw PCA, inverted)",
         "auc": auc_coher_raw},
    ]
    pd.DataFrame(rows).to_csv(out_dir / "readouts.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    sj = out_dir / "summary.json"
    if not sj.exists():
        with open(sj, "w") as f:
            json.dump({"estimator": est, "seeds": seeds,
                       "vech_gru_repair_rate": 0.0,
                       "note": "readouts recomputed by recompute_readouts.py",
                       "test_blocks": int(T - va_end)}, f, indent=2)
    print(f"-> {out_dir}/readouts.csv")


if __name__ == "__main__":
    main()
