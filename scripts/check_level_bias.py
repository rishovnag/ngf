#!/usr/bin/env python3
"""Diagnose the log-space level bias (candidate recipe v3).

Hypothesis: NGF fuses lambda/d in log space; exponentiating smoothed
logs biases the forecast level DOWN (Jensen), and QLIKE punishes
under-prediction asymmetrically. If confirmed, a level correction
calibrated on train/validation only is a principled fix.

This script measures, on the VALIDATION region only (never test):
  - trace ratio   E[tr(Sigma_obs) / tr(H)]        (>1 => under-prediction)
  - log-det gap   E[logdet(Sigma_obs) - logdet(H)]
  - the QLIKE improvement from a scalar level multiplier c* fit on
    validation (H -> c*H, c* = mean trace ratio), per seed.

Read-only with respect to results/: prints the verdict, writes
results/{tag}/level_bias.csv. It does NOT modify the model. If the
verdict is positive, recipe v3 = apply the correction inside
reconstruct() with c estimated per-seed on train/val, document, rerun.

Usage: python scripts/check_level_bias.py [--tag main_v2]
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
from ngf.data import load_store
from ngf.evaluation import qlike_np
from ngf.model import NGF, filter_series
from ngf.train import prepare, splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main_v2")
    args = ap.parse_args()
    cfg = load_config()
    out_dir = Path(cfg["results_dir"]) / args.tag
    snap = out_dir / "config_snapshot.json"
    if snap.exists():
        with open(snap) as f:
            cfg.update(json.load(f))

    store = load_store(cfg["rcov_store"])
    est = cfg["rcov_estimator"]
    Sig_np = store[est]
    T, N, _ = Sig_np.shape
    tr_end, va_end = splits(T, cfg)
    Sig, exog = prepare(store, cfg, est)

    rows = []
    for pth in sorted(glob.glob(str(out_dir / "ngf_seed*.pth"))):
        seed = int(Path(pth).stem.replace("ngf_seed", ""))
        model = NGF(N, cfg["k"], cfg).double()
        model.load_state_dict(torch.load(pth, map_location="cpu"))
        res = filter_series(model, Sig[:va_end], exog[:va_end], cfg,
                            horizons=(1,))
        # one_step[i] forecasts block i+2; validation slice only
        fc = res["one_step"].numpy()
        val_blocks = [t for t in range(max(2, tr_end), va_end)]
        ratios, ld_gaps, q0, q1 = [], [], [], []
        for t in val_blocks:
            H = fc[t - 2]
            S = Sig_np[t]
            ratios.append(np.trace(S) / np.trace(H))
            s_h = np.linalg.slogdet(H)
            s_s = np.linalg.slogdet(S)
            if s_h[0] > 0 and s_s[0] > 0:
                ld_gaps.append(s_s[1] - s_h[1])
        c_star = float(np.mean(ratios))
        for t in val_blocks:
            H = fc[t - 2]
            q0.append(qlike_np(H, Sig_np[t]))
            q1.append(qlike_np(c_star * H, Sig_np[t]))
        rows.append({
            "seed": seed,
            "trace_ratio_mean": c_star,
            "trace_ratio_median": float(np.median(ratios)),
            "logdet_gap_mean": float(np.mean(ld_gaps)),
            "val_qlike_raw": float(np.nanmean(q0)),
            "val_qlike_level_corrected": float(np.nanmean(q1)),
            "c_star": c_star,
        })
        r = rows[-1]
        print(f"seed {seed}: trace ratio {r['trace_ratio_mean']:.4f} "
              f"(median {r['trace_ratio_median']:.4f}) | logdet gap "
              f"{r['logdet_gap_mean']:+.4f} | val QLIKE {r['val_qlike_raw']:.4f}"
              f" -> corrected {r['val_qlike_level_corrected']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "level_bias.csv", index=False)
    m = df.mean(numeric_only=True)
    print(f"\nMEAN over seeds: trace ratio {m['trace_ratio_mean']:.4f} | "
          f"QLIKE {m['val_qlike_raw']:.4f} -> {m['val_qlike_level_corrected']:.4f}")
    verdict = (m["trace_ratio_mean"] > 1.01 and
               m["val_qlike_level_corrected"] < m["val_qlike_raw"] - 0.05)
    print("VERDICT:", "bias CONFIRMED — recipe v3 justified"
          if verdict else "bias not material — freeze and write the paper")
    print(f"-> {out_dir}/level_bias.csv")


if __name__ == "__main__":
    main()
