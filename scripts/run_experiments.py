#!/usr/bin/env python3
"""Estimate the single forecasters of a panel and store their forecasts.

    python scripts/run_experiments.py --config configs/panel_a_seasonal.yaml --tag seasonal

Models: the factor-subspace filter (NGF), the two estimated benchmarks
(Euclidean vech-GRU, SPD-SRU), each with five seeds, and the benchmarks
without an estimated network (EWMA, DCC-GARCH, DCC-NL, Cholesky-HAR,
Ledoit-Wolf, geodesic random walk, GROUSE, PETRELS).

With `deseasonalize: true` every model is fitted to the covariance with
the intraday level factor removed, and its forecasts are returned to the
original scale before they are scored and stored; "EWMA" is then the
diurnal EWMA at cfg["ewma_lambda"], and likewise for every benchmark.

Writes, under {results_dir}/{tag}/:
    config_snapshot.json
    ngf_seed{s}.pth                 weights of the filter
    {ngf,vech,spdsru}_training.csv  training histories by seed
    {ngf,vech,spdsru}_qlike_h{h}_per_seed.npy   test QLIKE by seed and block
    qlike_{model}_h{h}.csv          test QLIKE by block (mean over seeds)
    summary.json
    forecasts/{model}.npz           forecasts of every seed on the validation
                                    and test samples (ngf.forecast_store), the
                                    input of scripts/combination_analysis.py;
                                    large, not under version control

Options for partial runs:
    --reuse-ngf TAG    load the filter from {results_dir}/TAG/ngf_seed{s}.pth
                       instead of estimating it (TAG may be the run itself:
                       this regenerates forecasts/ from stored weights)
    --controls-only    estimate and write only the two estimated benchmarks
    --skip-vech, --skip-spdsru, --skip-dcc, --skip-trackers
    --no-forecasts     do not write forecasts/
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import (dcc_forecast, dcc_nl_forecast, ewma_forecast,
                           geodesic_rw_forecast, har_drd_forecast,
                           ledoit_wolf_forecast, spdsru_forecast,
                           subspace_tracker_forecast, vech_gru_forecast)
from ngf.config import load_config, save_config_snapshot
from ngf.data import deseasonalize_store, load_store, reseasonalize
from ngf.evaluation import qlike_series
from ngf.forecast_store import save_forecasts
from ngf.model import NGF
from ngf.train import ngf_forecasts, splits, train_ngf


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default="original")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--reuse-ngf", default=None, metavar="TAG")
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--skip-vech", action="store_true")
    ap.add_argument("--skip-spdsru", action="store_true")
    ap.add_argument("--skip-dcc", action="store_true")
    ap.add_argument("--skip-trackers", action="store_true")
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
    Sig = store["rcov"]                   # what the models are fitted to
    test_idx = np.arange(va_end, T)
    store_idx = np.arange(tr_end, T)      # forecasts kept: validation and test
    horizons = tuple(cfg["horizons"])
    print(f"T={T} blocks | train<{tr_end} val<{va_end} test={len(test_idx)} "
          f"| N={N} k={cfg['k']}")

    losses = {}                           # (model, h) -> test QLIKE by block

    def keep(name, fcs_by_seed, seed_ids=None):
        """Write forecasts already restricted to store_idx."""
        if not args.no_forecasts:
            save_forecasts(out_dir, name, fcs_by_seed, store_idx, seed_ids,
                           sliced=True)

    def score_seeds(name, stem, per_seed, history):
        """Per-seed losses, their mean over seeds, and the histories."""
        for h in horizons:
            arr = np.stack(per_seed[h])
            losses[(name, h)] = np.nanmean(arr, axis=0)
            np.save(out_dir / f"{stem}_qlike_h{h}_per_seed.npy", arr)
        if history:
            pd.DataFrame(history).to_csv(out_dir / f"{stem}_training.csv",
                                         index=False)

    # ── The filter ───────────────────────────────────────────────────────
    if not args.controls_only:
        per_seed, hist, fcs = {h: [] for h in horizons}, [], []
        for s in seeds:
            if args.reuse_ngf:
                src = (Path(cfg["results_dir"]) / args.reuse_ngf
                       / f"ngf_seed{s}.pth")
                print(f"\n── NGF seed {s} (weights from {src}) ──")
                model = NGF(N, cfg["k"], cfg).double()
                model.load_state_dict(torch.load(src, map_location="cpu"))
            else:
                print(f"\n── NGF seed {s} ──")
                model, info = train_ngf(store, cfg, seed=s)
                hist += [{"seed": s, **row} for row in info["history"]]
            torch.save(model.state_dict(), out_dir / f"ngf_seed{s}.pth")
            fc = reseasonalize(ngf_forecasts(model, store, cfg), season)
            fcs.append({h: fc[h][store_idx] for h in horizons})
            for h in horizons:
                per_seed[h].append(qlike_series(fc[h], Sig_raw, test_idx))
        score_seeds("NGF", "ngf", per_seed, hist)
        keep("NGF", fcs, seeds)
        del fcs

    # ── The two estimated benchmarks, on the filter's recipe ─────────────
    spdsru_params = None
    estimated = []
    if not args.skip_vech:
        estimated.append(("Euclidean vech-GRU", "vech"))
    if not args.skip_spdsru:
        estimated.append(("SPD-SRU", "spdsru"))
    for name, stem in estimated:
        print(f"\n── {name} ──")
        per_seed, hist, fcs = {h: [] for h in horizons}, [], []
        for s in seeds:
            if stem == "vech":
                fn = vech_gru_forecast
                fc = fn(Sig, tr_end, va_end, cfg, cfg["k"], seed=s,
                        horizons=horizons, exog=store["exog"])
            else:
                fn = spdsru_forecast
                fc, spdsru_params = fn(Sig, tr_end, va_end, cfg, seed=s,
                                       horizons=horizons)
            fc = reseasonalize(fc, season)
            for h in horizons:
                per_seed[h].append(qlike_series(fc[h], Sig_raw, test_idx))
            fcs.append({h: fc[h][store_idx] for h in horizons})
            hist += [{"seed": s, **row} for row in fn.last_history]
            print(f"  seed {s}: {len(fn.last_history)} epochs, test QLIKE "
                  f"h={horizons[0]} {np.nanmean(per_seed[horizons[0]][-1]):.4f}",
                  flush=True)
        score_seeds(name, stem, per_seed, hist)
        keep(name, fcs, seeds)
        del fcs

    # ── Benchmarks without an estimated network ──────────────────────────
    tracker_params = {}
    if not args.controls_only:
        print("\n── Benchmarks ──")
        fcs = {"EWMA": ewma_forecast(Sig, cfg["ewma_lambda"], horizons)}
        if not args.skip_dcc:
            print("  DCC-GARCH, DCC-NL...")
            fcs["DCC-GARCH"] = dcc_forecast(store["block_ret"], va_end,
                                            horizons)
            fcs["DCC-NL"] = dcc_nl_forecast(store["block_ret"], va_end,
                                            horizons)
        # the Cholesky-HAR; "HAR-DRD" is its key in the stores (ngf.labels)
        fcs["HAR-DRD"] = har_drd_forecast(Sig, va_end, tuple(cfg["har_lags"]),
                                          horizons)
        fcs["Ledoit-Wolf"] = ledoit_wolf_forecast(Sig, cfg["lw_window"],
                                                  horizons)
        fcs["Geodesic RW/drift"] = geodesic_rw_forecast(Sig, cfg["k"],
                                                        horizons=horizons)
        if not args.skip_trackers:
            for method, name in (("grouse", "GROUSE"), ("petrels", "PETRELS")):
                fcs[name], tracker_params[name] = subspace_tracker_forecast(
                    Sig, cfg["k"], tr_end, va_end, method,
                    ewma_lam=cfg["ewma_lambda"],
                    param_grid=cfg[f"{method}_param_grid"],
                    horizons=horizons)
                print(f"  {name}: selected parameter {tracker_params[name]}")
        for name, fc in fcs.items():
            fc = reseasonalize(fc, season)
            for h in horizons:
                losses[(name, h)] = qlike_series(fc[h], Sig_raw, test_idx)
            keep(name, [{h: fc[h][store_idx] for h in horizons}])

    for (name, h), ls in losses.items():
        safe = name.replace("/", "-").replace(" ", "_")
        pd.DataFrame({"t": test_idx, "qlike": ls}).to_csv(
            out_dir / f"qlike_{safe}_h{h}.csv", index=False)

    with open(out_dir / "summary.json", "w") as f:
        json.dump({
            "seeds": list(seeds),
            "epochs_limit": cfg["epochs"],
            "controls_only": bool(args.controls_only),
            "deseasonalize": season is not None,
            "phase_factors": (None if season is None
                              else [float(x) for x in season["s_b"]]),
            "tracker_params": tracker_params,
            "spdsru_n_params": spdsru_params,
            "test_blocks": int(len(test_idx)),
            "mean_test_qlike": {f"{n} h={h}": float(np.nanmean(ls))
                                for (n, h), ls in losses.items()},
        }, f, indent=2)
    print("\n" + "\n".join(f"  {n:22s} h={h}  {np.nanmean(ls):8.4f}"
                           for (n, h), ls in sorted(losses.items())))
    print(f"\nAll results -> {out_dir}")


if __name__ == "__main__":
    main()
