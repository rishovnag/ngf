#!/usr/bin/env python3
"""Placebo combinations: is the filter needed, or does any second
forecaster combined with EWMA gain the same?

For each benchmark forecaster F in {Ledoit-Wolf, HAR-DRD, DCC-GARCH,
DCC-NL, GROUSE, PETRELS} (and, optionally, SPD-SRU re-estimated under
the shared recipe), form the constant-weight convex combination

    H_b = (1 - b) * F + b * EWMA,   b on a 0.025 grid,

select b on the validation region, and score the test region. This is
exactly the recipe of fixed_beta_control.py applied to the frozen
Stage-1 NGF forecasts, which is re-run here as the reference row. All
Stage-1 benchmarks are recomputed deterministically from the frozen
results store with the published settings (tracker hyperparameters are
read from the Stage-1 summary.json). Nothing is typed by hand.

Reports per forecaster and horizon: beta*, validation and test QLIKE at
beta*, test QLIKE at beta = 0.5, and Diebold-Mariano statistics of the
combination at beta* against (i) EWMA, (ii) the trained NGF-FC series,
and (iii) the NGF constant-weight control at its own beta*.

Writes
  <out>/placebo_combinations.csv
  <table-out>/table_v2_placebo.tex

Usage (ngf2 root):
    python scripts/placebo_combinations.py [--config CONFIG.yaml]
        [--v1-dir ../results/main_v3] [--fc-dir results/fc_main]
        [--out results/placebo] [--table-out ../paper]
        [--skip-dcc] [--skip-trackers] [--with-spdsru]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import (dcc_forecast, dcc_nl_forecast, ewma_forecast,
                           har_drd_forecast, ledoit_wolf_forecast,
                           spdsru_forecast, subspace_tracker_forecast)
from ngf.data import load_store
from ngf.evaluation import dm_test, qlike_series
from ngf.model import NGF
from ngf.train import ngf_forecasts, splits
from ngf2.config import load_config, save_config_snapshot


def sweep(fcs_by_seed, ew, Sig, val_idx, test_idx, h, betas):
    """fcs_by_seed: list of forecast dicts (one per seed; benchmarks have
    one entry). Returns list of dicts with beta, val, test, test_series."""
    rows = []
    for b in betas:
        val_ls, test_ls = [], []
        for fc in fcs_by_seed:
            Hb = (1.0 - b) * fc[h] + b * ew[h]
            val_ls.append(qlike_series(Hb, Sig, val_idx))
            test_ls.append(qlike_series(Hb, Sig, test_idx))
        rows.append({"beta": float(b),
                     "val": float(np.nanmean(np.stack(val_ls))),
                     "test": float(np.nanmean(np.stack(test_ls))),
                     "test_series": np.nanmean(np.stack(test_ls), axis=0)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 5])
    ap.add_argument("--v1-dir", default="../results/main_v3")
    ap.add_argument("--fc-dir", default="results/fc_main")
    ap.add_argument("--out", default="results/placebo")
    ap.add_argument("--table-out", default="../paper")
    ap.add_argument("--skip-dcc", action="store_true")
    ap.add_argument("--skip-trackers", action="store_true")
    ap.add_argument("--with-spdsru", action="store_true",
                    help="re-estimate SPD-SRU (5 seeds) and include it")
    args = ap.parse_args()
    cfg = load_config(args.config, horizons=args.horizons)
    horizons = tuple(args.horizons)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out_dir))
    v1_dir = Path(args.v1_dir)

    store = load_store(cfg["rcov_store"])
    Sig = store[cfg["rcov_estimator"]]
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)
    val_idx = np.arange(tr_end, va_end)
    test_idx = np.arange(va_end, T)
    ew = ewma_forecast(Sig, cfg["ewma_lambda"], horizons)

    # ── forecasters ──────────────────────────────────────────────────────
    forecasters = {}  # label -> list of forecast dicts (per seed)
    print("frozen Stage-1 NGF forecasts per seed ...")
    seed_fcs = []
    for s in cfg["seeds"]:
        m = NGF(N, cfg["k"], cfg).double()
        m.load_state_dict(torch.load(v1_dir / f"ngf_seed{s}.pth",
                                     map_location="cpu"))
        fc, _ = ngf_forecasts(m, store, cfg)
        seed_fcs.append(fc)
    forecasters["NGF (frozen Stage-1)"] = seed_fcs

    print("Ledoit-Wolf ...")
    forecasters["Ledoit-Wolf"] = [ledoit_wolf_forecast(Sig, cfg["lw_window"],
                                                       horizons)]
    print("HAR-DRD ...")
    forecasters["HAR-DRD"] = [har_drd_forecast(Sig, va_end,
                                               tuple(cfg["har_lags"]), horizons)]
    if not args.skip_dcc:
        print("DCC-GARCH (slow) ...")
        forecasters["DCC-GARCH"] = [dcc_forecast(store["block_ret"], va_end,
                                                 horizons)]
        print("DCC-NL ...")
        forecasters["DCC-NL"] = [dcc_nl_forecast(store["block_ret"], va_end,
                                                 horizons)]
    if not args.skip_trackers:
        params = {}
        sj = v1_dir / "summary.json"
        if sj.exists():
            params = json.loads(sj.read_text()).get("tracker_params", {})
        for method, name in [("grouse", "GROUSE"), ("petrels", "PETRELS")]:
            print(f"{name} ...")
            grid = [params[name]] if name in params else cfg.get(f"{method}_param_grid")
            fc, p = subspace_tracker_forecast(Sig, cfg["k"], tr_end, va_end,
                                              method, ewma_lam=cfg["ewma_lambda"],
                                              param_grid=grid, horizons=horizons)
            forecasters[name] = [fc]
            print(f"  param = {p}")
    if args.with_spdsru:
        fcs = []
        for s in cfg["seeds"]:
            print(f"SPD-SRU seed {s} (re-estimation) ...")
            fc, _ = spdsru_forecast(Sig, tr_end, va_end, cfg, seed=s,
                                    horizons=horizons)
            fcs.append(fc)
        forecasters["SPD-SRU"] = fcs

    # ── sweeps, selection, tests ──────────────────────────────────────────
    betas = np.round(np.arange(0.0, 1.0001, 0.025), 3)
    rows = []
    for h in horizons:
        ew_test = qlike_series(ew[h], Sig, test_idx)
        fc_csv = Path(args.fc_dir) / f"qlike_NGF-FC_h{h}.csv"
        fc_loss = pd.read_csv(fc_csv)["qlike"].to_numpy() if fc_csv.exists() else None
        results = {}
        for label, fcs in forecasters.items():
            sw = sweep(fcs, ew, Sig, val_idx, test_idx, h, betas)
            best = min(sw, key=lambda r: r["val"])
            half = next(r for r in sw if abs(r["beta"] - 0.5) < 1e-9)
            alone = next(r for r in sw if abs(r["beta"]) < 1e-9)
            results[label] = (best, half, alone)
        ngf_best = results["NGF (frozen Stage-1)"][0]
        for label, (best, half, alone) in results.items():
            s_ew, p_ew, _ = dm_test(best["test_series"], ew_test, h=h)
            row = {"model": label, "horizon": h, "beta_star": best["beta"],
                   "val_at_beta_star": best["val"], "test_alone": alone["test"],
                   "test_at_beta_star": best["test"], "test_at_half": half["test"],
                   "ewma_test": float(np.nanmean(ew_test)),
                   "dm_vs_ewma": s_ew, "p_vs_ewma": p_ew}
            if fc_loss is not None:
                s_fc, p_fc, _ = dm_test(best["test_series"], fc_loss, h=h)
                row.update({"dm_vs_ngffc": s_fc, "p_vs_ngffc": p_fc})
            if label != "NGF (frozen Stage-1)":
                s_b, p_b, _ = dm_test(best["test_series"], ngf_best["test_series"], h=h)
                row.update({"dm_vs_ngf_blend": s_b, "p_vs_ngf_blend": p_b})
            rows.append(row)
            print(f"h={h} {label:22s} beta*={best['beta']:.3f} "
                  f"alone {alone['test']:.3f} -> blend {best['test']:.3f} "
                  f"(DM vs EWMA {s_ew:+.2f}, p={p_ew:.3f})")
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "placebo_combinations.csv", index=False)

    # ── LaTeX fragment ────────────────────────────────────────────────────
    def star(p):
        return "$^{***}$" if p < 0.01 else "$^{**}$" if p < 0.05 else "$^{*}$" if p < 0.10 else ""
    lines = ["\\begin{tabular}{llccccc}", "\\toprule",
             "Second forecaster & $h$ & $\\beta^\\ast$ & alone & "
             "combined & DM vs EWMA & DM vs NGF comb. \\\\", "\\midrule"]
    for label in forecasters:
        for h in horizons:
            r = df[(df.model == label) & (df.horizon == h)].iloc[0]
            vs_ngf = ("---" if label == "NGF (frozen Stage-1)" else
                      f"${r['dm_vs_ngf_blend']:+.2f}${star(r['p_vs_ngf_blend'])}")
            lines.append(f"{label} & {h} & {r['beta_star']:.3f} & "
                         f"{r['test_alone']:.3f} & {r['test_at_beta_star']:.3f} & "
                         f"${r['dm_vs_ewma']:+.2f}${star(r['p_vs_ewma'])} & {vs_ngf} \\\\")
    ew1 = df[df.horizon == horizons[0]]["ewma_test"].iloc[0]
    lines += ["\\midrule", f"EWMA alone & {horizons[0]} & --- & {ew1:.3f} & --- & --- & --- \\\\"]
    if len(horizons) > 1:
        ew5 = df[df.horizon == horizons[1]]["ewma_test"].iloc[0]
        lines += [f"EWMA alone & {horizons[1]} & --- & {ew5:.3f} & --- & --- & --- \\\\"]
    lines += ["\\bottomrule", "\\end{tabular}"]
    tpath = Path(args.table_out) / "table_v2_placebo.tex"
    tpath.parent.mkdir(parents=True, exist_ok=True)
    tpath.write_text("\n".join(lines) + "\n")
    print(f"-> {out_dir / 'placebo_combinations.csv'}\n-> {tpath}")


if __name__ == "__main__":
    main()
