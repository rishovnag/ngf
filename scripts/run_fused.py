#!/usr/bin/env python3
"""Estimate the fused filter (NGF-FC) of a panel and store its forecasts.

    python scripts/run_fused.py --config configs/panel_a_fc_frozen_seasonal.yaml --tag fc_frozen_seasonal

Joint recipe: the filter, the smoothing rate and the weight network are
estimated together. Frozen recipe (`freeze_base: true`): the filter is
read from `base_checkpoint_dir`, the run of scripts/run_experiments.py on
the same scale, and only the smoothing rate and the weight network are
estimated. With `deseasonalize: true` the smoother is a diurnal EWMA
with an estimated rate.

Writes, under {results_dir}/{tag}/:
    config_snapshot.json
    fc_seed{s}.pth                  weights
    fc_training.csv                 training histories by seed
    fc_qlike_h{h}_per_seed.npy      test QLIKE by seed and block
    qlike_NGF-FC_h{h}.csv           test QLIKE by block (mean over seeds)
    summary.json                    estimated rate and mean weight by seed
    forecasts/NGF-FC.npz            forecasts on the validation and test
                                    samples (not under version control)

    --reuse TAG   load the weights from {results_dir}/TAG/fc_seed{s}.pth
                  instead of estimating (TAG may be the run itself: this
                  regenerates forecasts/ from stored weights)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.config import load_config, save_config_snapshot
from ngf.data import deseasonalize_store, load_store, reseasonalize
from ngf.evaluation import qlike_series
from ngf.forecast_store import save_forecasts
from ngf.fusion import build_model, fusion_forecasts, train_fusion
from ngf.train import splits

NAME = "NGF-FC"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--reuse", default=None, metavar="TAG")
    ap.add_argument("--no-forecasts", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out_dir = Path(cfg["results_dir"]) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out_dir))

    store = load_store(cfg["rcov_store"])
    Sig_raw = store["rcov"]               # targets: always the original scale
    T, N, _ = Sig_raw.shape
    tr_end, va_end = splits(T, cfg)
    season = None
    if cfg["deseasonalize"]:
        store, season = deseasonalize_store(store, tr_end,
                                            cfg["blocks_per_session"])
        print(f"deseasonalized run | phase factors {np.round(season['s_b'], 3)}")
    test_idx = np.arange(va_end, T)
    store_idx = np.arange(tr_end, T)      # forecasts kept: validation and test
    horizons = tuple(cfg["horizons"])
    print(f"T={T} | train<{tr_end} val<{va_end} test={len(test_idx)} | "
          f"N={N} k={cfg['k']} | freeze_base={cfg['freeze_base']}")

    per_seed = {h: [] for h in horizons}
    hist, fcs, betas, gammas = [], [], [], []
    for s in seeds:
        if args.reuse:
            src = Path(cfg["results_dir"]) / args.reuse / f"fc_seed{s}.pth"
            print(f"\n── {NAME} seed {s} (weights from {src}) ──")
            model = build_model(N, cfg, s)
            model.load_state_dict(torch.load(src, map_location="cpu"))
        else:
            print(f"\n── {NAME} seed {s} ──")
            model, info = train_fusion(store, cfg, seed=s)
            hist += [{"seed": s, **row} for row in info["history"]]
        torch.save(model.state_dict(), out_dir / f"fc_seed{s}.pth")
        fc, res = fusion_forecasts(model, store, cfg)
        fc = reseasonalize(fc, season)
        fcs.append({h: fc[h][store_idx] for h in horizons})
        for h in horizons:
            per_seed[h].append(qlike_series(fc[h], Sig_raw, test_idx))
        betas.append(float(res["betas"].mean()))
        gammas.append(res["gamma"])
    if hist:
        pd.DataFrame(hist).to_csv(out_dir / "fc_training.csv", index=False)
    if not args.no_forecasts:
        save_forecasts(out_dir, NAME, fcs, store_idx, seeds, sliced=True)
    mean_qlike = {}
    for h in horizons:
        arr = np.stack(per_seed[h])
        np.save(out_dir / f"fc_qlike_h{h}_per_seed.npy", arr)
        ls = np.nanmean(arr, axis=0)
        mean_qlike[f"h={h}"] = float(np.nanmean(ls))
        pd.DataFrame({"t": test_idx, "qlike": ls}).to_csv(
            out_dir / f"qlike_{NAME}_h{h}.csv", index=False)

    with open(out_dir / "summary.json", "w") as f:
        json.dump({
            "seeds": list(seeds),
            "epochs_limit": cfg["epochs"],
            "freeze_base": bool(cfg["freeze_base"]),
            "learned_gamma_per_seed": gammas,
            "mean_beta_per_seed": betas,
            "deseasonalize": season is not None,
            "phase_factors": (None if season is None
                              else [float(x) for x in season["s_b"]]),
            "test_blocks": int(len(test_idx)),
            "mean_test_qlike": mean_qlike,
        }, f, indent=2)
    print(f"\n{NAME}: test QLIKE {mean_qlike}\nAll results -> {out_dir}")


if __name__ == "__main__":
    main()
