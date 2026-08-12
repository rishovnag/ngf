#!/usr/bin/env python3
"""v2 experiment driver: train the Phase 2 estimators and score them
against EWMA and the frozen v1 results under the unchanged protocol.

Usage (from the ngf2/ repository root, with the parent v1 repo installed):
    python scripts/run_experiments.py --config configs/panel_a_fc.yaml \
        --tag fc_main [--seeds 0 1 2 3 4] [--variant fc|br|fcbr]
        [--reuse-v1-losses ../results/main_v2]

Produces, under results/{tag}/:
    qlike_{model}_h{h}.csv    per-block QLIKE loss series (test region)
    dm_tests.csv              DM of the v2 model vs EWMA, v1 NGF, and any
                              frozen v1 loss series found in --reuse-v1-losses
    mcs_subperiods.csv        MCS per chronological sub-period (h = 1)
    gmv.csv                   GMV realized variance + turnover
    readouts.csv              factor-coherence AUC of the v2 filtered
                              subspace vs raw rolling PCA
    v2_training.csv           per-seed training histories
    v2_seed{s}.pth            model weights
    summary.json              learned gamma, mean beta, tau activation
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import ewma_forecast, ledoit_wolf_forecast
from ngf.data import event_block_labels, load_events, load_store
from ngf.evaluation import (dm_test, gmv_backtest, mcs, projection_residual,
                            qlike_series, roc_curve_np)
from ngf.state import decompose
from ngf.train import splits

from ngf2.config import load_config, save_config_snapshot
from ngf2.train import fusion_forecasts, train_fusion

MODEL_NAME = {"fc": "NGF-FC", "br": "NGF-BR", "fcbr": "NGF-FC+BR"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default="fc_main")
    ap.add_argument("--variant", default=None,
                    help="fc | br | fcbr (default from config)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--estimator", default=None)
    ap.add_argument("--reuse-v1-losses", default=None, metavar="DIR",
                    help="v1 results directory (e.g. ../results/main_v2): "
                         "any qlike_{model}_h{h}.csv found there joins the "
                         "DM/MCS comparison as a frozen series")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.variant:
        cfg = load_config(args.config, variant=args.variant)
    est = args.estimator or cfg["rcov_estimator"]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    name = MODEL_NAME[cfg["variant"]]
    out_dir = Path(cfg["results_dir"]) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out_dir))

    store = load_store(cfg["rcov_store"])
    Sig = store[est]
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)
    test_idx = np.arange(va_end, T)
    horizons = tuple(cfg["horizons"])
    print(f"T={T} | train<{tr_end} val<{va_end} test={len(test_idx)} | "
          f"estimator={est} | k={cfg['k']} | variant={name} | "
          f"fuse={cfg['fuse_space']} anchor={cfg['anchor_space']} | "
          f"freeze_base={cfg['freeze_base']}")

    # ── v2 model: train per seed ─────────────────────────────────────────
    v2_losses = {h: [] for h in horizons}
    hist_rows, U_by_seed = [], []
    betas_mean, gammas, tau_active = [], [], []
    for s in seeds:
        print(f"\n── {name} seed {s} ──")
        model, info = train_fusion(store, cfg, seed=s, estimator=est)
        torch.save(model.state_dict(), out_dir / f"v2_seed{s}.pth")
        for row in info["history"]:
            hist_rows.append({"seed": s, **row})
        fc, res = fusion_forecasts(model, store, cfg, estimator=est)
        for h in horizons:
            v2_losses[h].append(qlike_series(fc[h], Sig, test_idx))
        U_by_seed.append(res["U_filtered"].numpy())
        betas_mean.append(float(res["betas"].mean()))
        gammas.append(res["gamma"])
        if res["taus"] is not None:
            tau_active.append(float((res["taus"] < 1.0).float().mean()))
    pd.DataFrame(hist_rows).to_csv(out_dir / "v2_training.csv", index=False)
    losses = {}
    for h in horizons:
        arr = np.stack(v2_losses[h])
        losses[(name, h)] = np.nanmean(arr, axis=0)
        np.save(out_dir / f"v2_qlike_h{h}_per_seed.npy", arr)

    # ── References: EWMA (+ Ledoit-Wolf) computed fresh; v1 series frozen ─
    fcs = {"EWMA": ewma_forecast(Sig, cfg["ewma_lambda"], horizons),
           "Ledoit-Wolf": ledoit_wolf_forecast(Sig, cfg["lw_window"],
                                               horizons)}
    for bname, bfc in fcs.items():
        for h in horizons:
            losses[(bname, h)] = qlike_series(bfc[h], Sig, test_idx)
    if args.reuse_v1_losses:
        v1_dir = Path(args.reuse_v1_losses)
        for f in sorted(v1_dir.glob("qlike_*_h*.csv")):
            stem = f.stem[len("qlike_"):]
            mname, hpart = stem.rsplit("_h", 1)
            mname = mname.replace("_", " ").replace("-", "-")
            h = int(hpart)
            if h not in horizons or mname in ("EWMA", "Ledoit-Wolf"):
                continue
            df = pd.read_csv(f)
            if len(df) == len(test_idx):
                losses[(f"v1:{mname}", h)] = df["qlike"].to_numpy()
        print(f"  reused frozen v1 series: "
              f"{sorted({m for (m, _) in losses if m.startswith('v1:')})}")

    for (mname, h), ls in losses.items():
        safe = mname.replace("/", "-").replace(" ", "_").replace(":", "-")
        pd.DataFrame({"t": test_idx, "qlike": ls}).to_csv(
            out_dir / f"qlike_{safe}_h{h}.csv", index=False)

    # ── DM tests vs the v2 model ─────────────────────────────────────────
    dm_rows = []
    for (mname, h), ls in losses.items():
        if mname == name:
            continue
        stat, p, diff = dm_test(losses[(name, h)], ls, h=h)
        dm_rows.append({"model": mname, "horizon": h,
                        "mean_qlike_model": np.nanmean(ls),
                        f"mean_qlike_{name}": np.nanmean(losses[(name, h)]),
                        "dm_stat": stat, "dm_p": p,
                        "mean_diff_v2_minus": diff})
    dm_df = pd.DataFrame(dm_rows).sort_values(["horizon", "model"])
    dm_df.to_csv(out_dir / "dm_tests.csv", index=False)
    print("\n", dm_df.to_string(index=False))

    # ── MCS per chronological sub-period (h = 1) ─────────────────────────
    mcs_rows = []
    sub_edges = np.linspace(0, len(test_idx),
                            cfg["n_subperiods"] + 1).astype(int)
    for sp in range(cfg["n_subperiods"]):
        sl = slice(sub_edges[sp], sub_edges[sp + 1])
        sub_losses = {m: ls[sl] for (m, h), ls in losses.items() if h == 1}
        surv, pvals = mcs(sub_losses, cfg["mcs_alpha"],
                          cfg["mcs_bootstrap"], cfg["mcs_block_len"])
        for m, pv in pvals.items():
            mcs_rows.append({"subperiod": sp + 1, "model": m,
                             "mcs_p": pv, "in_mcs": m in surv})
    pd.DataFrame(mcs_rows).to_csv(out_dir / "mcs_subperiods.csv", index=False)

    # ── GMV (h = 1): v2 (last seed) + fresh references ───────────────────
    bpy = cfg["blocks_per_session"] * 250
    gmv_rows = [{"model": name, **gmv_backtest(fc[1], Sig, test_idx, bpy)}]
    for bname, bfc in fcs.items():
        gmv_rows.append({"model": bname,
                         **gmv_backtest(bfc[1], Sig, test_idx, bpy)})
    pd.DataFrame(gmv_rows).to_csv(out_dir / "gmv.csv", index=False)

    # ── Readout preservation: factor-coherence AUC (test region) ────────
    events = load_events(cfg["events_file"])
    labels_full = event_block_labels(store, events)
    R_blocks = np.stack([np.linalg.cholesky(
        Sig[t] + 1e-12 * np.eye(N)) for t in range(2, T)])
    U_filt = np.mean(np.stack(U_by_seed), axis=0)
    a_t = projection_residual(U_filt, R_blocks)
    labels_a = labels_full[2:]
    test_sl = slice(va_end - 2, len(a_t))
    _, _, auc_coher = roc_curve_np(-a_t[test_sl], labels_a[test_sl])
    obs = decompose(torch.as_tensor(Sig, dtype=torch.float64), cfg["k"])
    U_raw = obs.U[1: 1 + len(U_filt)].numpy()
    a_raw = projection_residual(U_raw, R_blocks)
    _, _, auc_coher_raw = roc_curve_np(-a_raw[test_sl], labels_a[test_sl])
    pd.DataFrame([
        {"statistic": f"Factor-coherence ROC AUC ({name} subspace)",
         "auc": auc_coher},
        {"statistic": "Factor-coherence ROC AUC (raw PCA)",
         "auc": auc_coher_raw},
    ]).to_csv(out_dir / "readouts.csv", index=False)

    with open(out_dir / "summary.json", "w") as f:
        json.dump({
            "variant": name, "estimator": est, "seeds": list(seeds),
            "fuse_space": cfg["fuse_space"],
            "anchor_space": cfg["anchor_space"],
            "freeze_base": bool(cfg["freeze_base"]),
            "learned_gamma_per_seed": gammas,
            "mean_beta_per_seed": betas_mean,
            "tau_activation_rate_per_seed": tau_active or None,
            "factor_coherence_auc": auc_coher,
            "test_blocks": int(len(test_idx)),
        }, f, indent=2)
    print(f"\nAll results -> {out_dir}")


if __name__ == "__main__":
    main()
