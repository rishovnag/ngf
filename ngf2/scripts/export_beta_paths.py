#!/usr/bin/env python3
"""Export the learned fusion-gate paths beta_t (and gamma) for the
mechanism-audit section of the unified paper.

For each seed checkpoint of a results tag: run the fused filter over
the full series, save per-block beta, and summarize state dependence —
mean beta by realized-variance decile and by calm/stress label, plus
an OLS slope of beta on log realized variance (test region).

Usage (repo root):
    python scripts/export_beta_paths.py --config configs/panel_a_fc.yaml \
        --tag fc_main [--seeds 0 1 2 3 4]
Writes results/{tag}/beta_paths.csv and results/{tag}/beta_summary.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.data import event_block_labels, load_events, load_store
from ngf.train import prepare, splits

from ngf2.config import load_config
from ngf2.fusion import filter_series_fused
from ngf2.train import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default="fc_main")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--estimator", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out_dir = Path(cfg["results_dir"]) / args.tag
    store = load_store(cfg["rcov_store"])
    Sig, exog = prepare(store, cfg, args.estimator)
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)

    # realized variance per block (trace of the observed RCOV)
    rv = np.array([np.trace(store[args.estimator or cfg["rcov_estimator"]][t])
                   for t in range(T)])
    try:
        events = load_events(cfg["events_file"])
        labels = event_block_labels(store, events)
    except Exception:
        labels = np.zeros(T, dtype=bool)

    rows, summ = [], []
    for s in seeds:
        model = build_model(N, cfg, seed=s)
        state = torch.load(out_dir / f"v2_seed{s}.pth", map_location="cpu")
        model.load_state_dict(state)
        res = filter_series_fused(model, Sig, exog, cfg, horizons=(1,))
        beta = res["betas"].numpy()               # beta[i] gates block i+2
        t_idx = np.arange(2, T)                   # block being forecast
        for i in range(len(beta)):
            rows.append({"seed": s, "t": int(t_idx[i]),
                         "beta": float(beta[i])})
        # test-region summaries
        m = t_idx >= va_end
        b, r, lab = beta[m], rv[t_idx[m]], labels[t_idx[m]].astype(bool)
        dec = np.digitize(r, np.quantile(r, np.linspace(0, 1, 11)[1:-1]))
        by_dec = [float(b[dec == d].mean()) for d in range(10)]
        X = np.log(r)
        slope = float(np.polyfit(X, b, 1)[0])
        summ.append({"seed": s, "gamma": res["gamma"],
                     "beta_mean": float(b.mean()),
                     "beta_sd": float(b.std()),
                     "beta_calm": float(b[~lab].mean()),
                     "beta_stress": float(b[lab].mean())
                     if lab.any() else np.nan,
                     "slope_beta_on_logRV": slope,
                     **{f"beta_dec{d+1}": v for d, v in enumerate(by_dec)}})
        print(f"seed {s}: gamma={res['gamma']:.4f} beta mean {b.mean():.3f} "
              f"calm {b[~lab].mean():.3f} "
              f"stress {(b[lab].mean() if lab.any() else float('nan')):.3f} "
              f"slope(logRV) {slope:+.4f}")
    pd.DataFrame(rows).to_csv(out_dir / "beta_paths.csv", index=False)
    pd.DataFrame(summ).to_csv(out_dir / "beta_summary.csv", index=False)
    print(f"-> {out_dir}/beta_paths.csv, beta_summary.csv")


if __name__ == "__main__":
    main()
