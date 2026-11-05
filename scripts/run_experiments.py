#!/usr/bin/env python3
"""Main experiment driver: NGF (5 seeds) + all baselines + inference.

Usage:
    python scripts/run_experiments.py [--config CONFIG.yaml] [--tag main]
        [--seeds 0 1 2 3 4] [--estimator subsampled]

Produces, under results/{tag}/:
    qlike_{model}_h{h}.csv    — per-block QLIKE loss series (test region)
    dm_tests.csv              — DM stats/p-values of each model vs NGF
    mcs_subperiods.csv        — MCS surviving sets per chronological sub-period
    gmv.csv                   — GMV realized variance + turnover per model
    readouts.csv              — CUSUM detection metrics; projection-residual AUC
    ngf_training.csv          — per-seed training histories
    ngf_seed{s}.pth           — model weights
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
from ngf.data import load_events, load_store, event_block_labels
from ngf.baselines import (dcc_forecast, dcc_nl_forecast, ewma_forecast,
                           geodesic_rw_forecast, har_drd_forecast,
                           ledoit_wolf_forecast, spdsru_forecast,
                           subspace_tracker_forecast, vech_gru_forecast)
from ngf.evaluation import (cusum_alarms, detection_metrics, dm_test,
                            gmv_backtest, mcs, projection_residual,
                            qlike_series, roc_curve_np)
from ngf.train import ngf_forecasts, splits, train_ngf
from ngf.state import decompose
from ngf.geometry import grassmann_dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--estimator", default=None,
                    help="subsampled | kernel | onemin (default from config)")
    ap.add_argument("--skip-dcc", action="store_true")
    ap.add_argument("--skip-trackers", action="store_true",
                    help="skip the GROUSE/PETRELS revision baselines")
    ap.add_argument("--skip-spdsru", action="store_true",
                    help="skip the SPD-SRU manifold-deep-learning baseline")
    ap.add_argument("--skip-vech", action="store_true",
                    help="skip the Euclidean vech-GRU control (for "
                         "diagnosis runs where only NGF is retrained)")
    ap.add_argument("--reuse-ngf", default=None, metavar="TAG",
                    help="load trained NGF weights from "
                         "results/TAG/ngf_seed{s}.pth instead of retraining "
                         "— keeps the frozen NGF forecasts so revision "
                         "baselines are compared against the published run")
    args = ap.parse_args()
    cfg = load_config(args.config)
    est = args.estimator or cfg["rcov_estimator"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    out_dir = Path(cfg["results_dir"]) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out_dir))

    store = load_store(cfg["rcov_store"])
    Sig = store[est]
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)
    test_idx = np.arange(va_end, T)
    horizons = tuple(cfg["horizons"])
    print(f"T={T} blocks | train<{tr_end} val<{va_end} test={len(test_idx)} "
          f"| estimator={est} | k={cfg['k']}")

    # ── NGF: train per seed ──────────────────────────────────────────────
    ngf_losses = {h: [] for h in horizons}
    hist_rows, vel_by_seed, U_by_seed = [], [], []
    for s in seeds:
        if args.reuse_ngf:
            src = Path(cfg["results_dir"]) / args.reuse_ngf / f"ngf_seed{s}.pth"
            print(f"\n── NGF seed {s} (reusing {src}) ──")
            from ngf.model import NGF
            model = NGF(N, cfg["k"], cfg).double()
            model.load_state_dict(torch.load(src, map_location="cpu"))
            info = {"history": []}
        else:
            print(f"\n── NGF seed {s} ──")
            model, info = train_ngf(store, cfg, seed=s, estimator=est)
        torch.save(model.state_dict(), out_dir / f"ngf_seed{s}.pth")
        for row in info["history"]:
            hist_rows.append({"seed": s, **row})
        ngf_fc, res = ngf_forecasts(model, store, cfg, estimator=est)
        for h in horizons:
            ngf_losses[h].append(qlike_series(ngf_fc[h], Sig, test_idx))
        vel_by_seed.append(res["velocity"].numpy())
        U_by_seed.append(res["U_filtered"].numpy())
    pd.DataFrame(hist_rows).to_csv(out_dir / "ngf_training.csv", index=False)
    # seed-mean loss series (paper reports seed means with dispersion)
    losses = {}
    for h in horizons:
        arr = np.stack(ngf_losses[h])
        losses[("NGF", h)] = np.nanmean(arr, axis=0)
        np.save(out_dir / f"ngf_qlike_h{h}_per_seed.npy", arr)

    # ── Baselines ────────────────────────────────────────────────────────
    print("\n── Baselines ──")
    fcs = {}
    fcs["EWMA"] = ewma_forecast(Sig, cfg["ewma_lambda"], horizons)
    if not args.skip_dcc:
        print("  DCC-GARCH (slowest baseline)...")
        fcs["DCC-GARCH"] = dcc_forecast(store["block_ret"], va_end, horizons)
        print("  DCC-NL (nonlinear-shrunk correlation target)...")
        fcs["DCC-NL"] = dcc_nl_forecast(store["block_ret"], va_end, horizons)
    fcs["HAR-DRD"] = har_drd_forecast(Sig, va_end, tuple(cfg["har_lags"]),
                                      horizons)
    fcs["Ledoit-Wolf"] = ledoit_wolf_forecast(Sig, cfg["lw_window"], horizons)
    fcs["Geodesic RW/drift"] = geodesic_rw_forecast(Sig, cfg["k"],
                                                    horizons=horizons)
    tracker_params = {}
    if not args.skip_trackers:
        for method, name in [("grouse", "GROUSE"), ("petrels", "PETRELS")]:
            print(f"  {name} (validation-tuned subspace tracker)...")
            fc, param = subspace_tracker_forecast(
                Sig, cfg["k"], tr_end, va_end, method,
                ewma_lam=cfg["ewma_lambda"],
                param_grid=cfg.get(f"{method}_param_grid"),
                horizons=horizons)
            fcs[name] = fc
            tracker_params[name] = param
            print(f"    selected param = {param}")
    repair_rates = []
    if not args.skip_vech:
        print("  Euclidean vech-GRU (training)...")
        vg_losses = {h: [] for h in horizons}
        for s in seeds:
            vfc, rep = vech_gru_forecast(Sig, tr_end, va_end, cfg, cfg["k"],
                                         seed=s, horizons=horizons)
            repair_rates.append(rep)
            for h in horizons:
                vg_losses[h].append(qlike_series(vfc[h], Sig, test_idx))
        for h in horizons:
            losses[("Euclidean vech-GRU", h)] = np.nanmean(
                np.stack(vg_losses[h]), axis=0)
    spdsru_params = None
    if not args.skip_spdsru:
        print("  SPD-SRU (manifold-deep-learning baseline, training)...")
        su_losses = {h: [] for h in horizons}
        for s in seeds:
            sfc, spdsru_params = spdsru_forecast(Sig, tr_end, va_end, cfg,
                                                 seed=s, horizons=horizons)
            for h in horizons:
                su_losses[h].append(qlike_series(sfc[h], Sig, test_idx))
        for h in horizons:
            arr = np.stack(su_losses[h])
            losses[("SPD-SRU", h)] = np.nanmean(arr, axis=0)
            np.save(out_dir / f"spdsru_qlike_h{h}_per_seed.npy", arr)
        spdsru_fc_last = sfc          # last seed, GMV (NGF convention)
    for name, fc in fcs.items():
        for h in horizons:
            losses[(name, h)] = qlike_series(fc[h], Sig, test_idx)

    # ── Loss series + headline table ─────────────────────────────────────
    for (name, h), ls in losses.items():
        safe = name.replace("/", "-").replace(" ", "_")
        pd.DataFrame({"t": test_idx, "qlike": ls}).to_csv(
            out_dir / f"qlike_{safe}_h{h}.csv", index=False)

    # ── DM tests vs NGF ──────────────────────────────────────────────────
    dm_rows = []
    for (name, h), ls in losses.items():
        if name == "NGF":
            continue
        stat, p, diff = dm_test(losses[("NGF", h)], ls, h=h)
        dm_rows.append({"model": name, "horizon": h,
                        "mean_qlike_model": np.nanmean(ls),
                        "mean_qlike_ngf": np.nanmean(losses[("NGF", h)]),
                        "dm_stat": stat, "dm_p": p, "mean_diff_ngf_minus": diff})
    dm_df = pd.DataFrame(dm_rows).sort_values(["horizon", "model"])
    dm_df.to_csv(out_dir / "dm_tests.csv", index=False)
    print("\n", dm_df.to_string(index=False))

    # ── MCS per chronological sub-period (h = 1) ─────────────────────────
    mcs_rows = []
    sub_edges = np.linspace(0, len(test_idx), cfg["n_subperiods"] + 1).astype(int)
    for sp in range(cfg["n_subperiods"]):
        sl = slice(sub_edges[sp], sub_edges[sp + 1])
        sub_losses = {name: ls[sl] for (name, h), ls in losses.items() if h == 1}
        surv, pvals = mcs(sub_losses, cfg["mcs_alpha"], cfg["mcs_bootstrap"],
                          cfg["mcs_block_len"])
        for m, pv in pvals.items():
            mcs_rows.append({"subperiod": sp + 1, "model": m,
                             "mcs_p": pv, "in_mcs": m in surv})
    mcs_df = pd.DataFrame(mcs_rows)
    mcs_df.to_csv(out_dir / "mcs_subperiods.csv", index=False)

    # ── GMV economic significance (h = 1) ────────────────────────────────
    bpy = cfg["blocks_per_session"] * 250
    gmv_rows = []
    for name, fc in fcs.items():
        r = gmv_backtest(fc[1], Sig, test_idx, bpy)
        gmv_rows.append({"model": name, **r})
    # NGF GMV from the last trained seed (per-seed loss series in the npy)
    gmv_rows.append({"model": "NGF",
                     **gmv_backtest(ngf_fc[1], Sig, test_idx, bpy)})
    if not args.skip_spdsru:
        gmv_rows.append({"model": "SPD-SRU",
                         **gmv_backtest(spdsru_fc_last[1], Sig,
                                        test_idx, bpy)})
    pd.DataFrame(gmv_rows).to_csv(out_dir / "gmv.csv", index=False)

    # ── Readouts: velocity CUSUM + projection residual (Sec. VI-G) ───────
    events = load_events(cfg["events_file"])
    labels_full = event_block_labels(store, events)          # length T
    # velocity[i] corresponds to block index i+1 (posterior at step t)
    labels = labels_full[1: T - 1]
    vel = np.mean(np.stack(vel_by_seed), axis=0)
    # CUSUM (kappa, h, center, scale) calibrated on the VALIDATION region
    # only, then frozen and applied to the test region (Sec. VI-G).
    v_lo, v_hi = tr_end - 1, va_end - 1           # velocity-index bounds
    from ngf.evaluation import calibrate_cusum
    rows = []
    obs = decompose(torch.as_tensor(Sig, dtype=torch.float64), cfg["k"])
    v_raw = grassmann_dist(obs.U[1:], obs.U[:-1]).numpy()[1:]
    for name, series in [("NGF velocity + CUSUM", vel),
                         ("Rolling-PCA velocity + CUSUM", v_raw)]:
        kap, hthr, ctr, scl, val_m = calibrate_cusum(
            series[v_lo: v_hi], labels[v_lo: v_hi],
            cfg["cusum_kappa_grid"], cfg["cusum_h_grid"],
            cfg["cusum_fa_cap_per_1k"])
        alarms = cusum_alarms(series[v_hi:], kap, hthr,
                              center=ctr, scale=scl)
        met = detection_metrics(alarms, labels[v_hi: v_hi + len(series) - v_hi])
        rows.append({"statistic": name, "kappa": kap, "h": hthr,
                     "val_detection_rate": val_m["detection_rate"], **met})
    # Projection residual ROC on the test region. Both directions are
    # reported: a_t as defined, and the factor-coherence statistic 1-a_t
    # (v1 finding: stress *tightens* factor structure, inverting the sign).
    R_blocks = np.stack([np.linalg.cholesky(
        Sig[t] + 1e-12 * np.eye(N)) for t in range(2, T)])
    U_filt = np.mean(np.stack(U_by_seed), axis=0)
    a_t = projection_residual(U_filt, R_blocks)
    labels_a = labels_full[2:]                     # a_t[i] ~ block i+2
    test_sl = slice(va_end - 2, len(a_t))
    _, _, auc_resid = roc_curve_np(a_t[test_sl], labels_a[test_sl])
    _, _, auc_coher = roc_curve_np(-a_t[test_sl], labels_a[test_sl])
    # raw rolling-PCA comparison under the same causality convention:
    # the raw subspace known after block t+1 is obs.U[t+1]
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

    with open(out_dir / "summary.json", "w") as f:
        json.dump({
            "estimator": est, "seeds": list(seeds),
            "vech_gru_repair_rate": (float(np.mean(repair_rates))
                                     if repair_rates else None),
            "tracker_params": tracker_params,
            "spdsru_n_params": spdsru_params,
            "test_blocks": int(len(test_idx)),
        }, f, indent=2)
    print(f"\nAll results -> {out_dir}")


if __name__ == "__main__":
    main()
