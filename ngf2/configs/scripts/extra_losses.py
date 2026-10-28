#!/usr/bin/env python3
"""Two robustness checks that need stored forecasts: a second consistent
loss (Frobenius / MSE) for every model, and the Engle-Colacito test on
the global-minimum-variance portfolio variances.

Frobenius loss.  L_F(H, Sigma) = ||H - Sigma||_F^2 is, like QLIKE, in
the class of loss functions that rank forecasts consistently under a
noisy proxy (Patton 2011; Laurent, Rombouts and Violante 2013). The
script scores every model on it over the test region and reports
Diebold-Mariano statistics against EWMA, so the QLIKE ranking of the
paper can be checked under a second loss.

Engle-Colacito test.  For two forecasters A and B, take the GMV weights
each implies, w = Sigma^{-1} 1 / (1' Sigma^{-1} 1), and the realized
variance of each portfolio on the same block, v_t = w' Sigma_t^{obs} w.
Engle and Colacito (2006) test E[v_{A,t} - v_{B,t}] = 0 with a HAC
t-statistic, which is the DM test of ngf.evaluation applied to the two
variance series. Negative statistic: A has the lower portfolio variance.
Learned models use the average of the five per-seed variance series.

Forecasts are recomputed from the frozen stores and released
checkpoints: NGF-FC (joint and frozen) from results/<dir>/v2_seed*.pth,
NGF from the Stage-1 checkpoints, and every Stage-1 benchmark with the
published settings. Nothing is typed by hand.

Writes
  <out>/frobenius.csv, <out>/engle_colacito.csv, per-model series csvs
  <table-out>/table_v2_frobenius.tex, <table-out>/table_v2_ec.tex

Usage (ngf2 root):
    python scripts/extra_losses.py [--fc-config configs/panel_a_fc.yaml]
        [--fc-dir results/fc_main]
        [--frozen-config configs/panel_a_fc_frozen.yaml]
        [--frozen-dir results/fc_frozen] [--v1-dir ../results/main_v3]
        [--out results/extra_losses] [--table-out ../paper]
        [--skip-dcc] [--skip-trackers] [--with-spdsru]
    python scripts/extra_losses.py --tables-only     # rebuild .tex from csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

FROB_SCALE = 1e7   # Frobenius losses are reported x 10^7 in the table


def star(p):
    return "$^{***}$" if p < 0.01 else "$^{**}$" if p < 0.05 else "$^{*}$" if p < 0.10 else ""


def write_frob_table(df, path, horizons):
    order = list(dict.fromkeys(df["model"]))
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Model & \\multicolumn{2}{c}{$h=1$} & \\multicolumn{2}{c}{$h=5$} \\\\",
             "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
             " & loss ($\\times 10^{7}$) & DM vs EWMA & loss ($\\times 10^{7}$) & DM vs EWMA \\\\",
             "\\midrule"]
    for label in order:
        cells = []
        for h in horizons:
            r = df[(df.model == label) & (df.horizon == h)].iloc[0]
            cells.append(f"{r['frobenius'] * FROB_SCALE:.3f}")
            cells.append("---" if label == "EWMA" else
                         f"${r['dm_vs_ewma']:+.2f}${star(r['p_vs_ewma'])}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def write_ec_table(ec, path):
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "A & B & var$_A$ & var$_B$ & difference & EC statistic \\\\", "\\midrule"]
    for _, r in ec.iterrows():
        lines.append(f"{r['A']} & {r['B']} & {r['var_A_ann']:.5f} & {r['var_B_ann']:.5f} & "
                     f"{r['diff_ann']:+.5f} & ${r['ec_stat']:+.2f}${star(r['p'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def frob_series(fc, Sig, idx):
    out = np.full(len(idx), np.nan)
    for i, t in enumerate(idx):
        H = fc[t]
        if np.any(np.isnan(H)):
            continue
        D = H - Sig[t]
        out[i] = float(np.sum(D * D))
    return out


def gmv_var_series(fc, Sig, idx):
    N = Sig.shape[-1]
    ones = np.ones(N)
    out = np.full(len(idx), np.nan)
    for i, t in enumerate(idx):
        H = fc[t]
        if np.any(np.isnan(H)):
            continue
        x = np.linalg.solve(H, ones)
        w = x / (ones @ x)
        out[i] = float(w @ Sig[t] @ w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc-config", default="configs/panel_a_fc.yaml")
    ap.add_argument("--fc-dir", default="results/fc_main")
    ap.add_argument("--frozen-config", default="configs/panel_a_fc_frozen.yaml")
    ap.add_argument("--frozen-dir", default="results/fc_frozen")
    ap.add_argument("--v1-dir", default="../results/main_v3")
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 5])
    ap.add_argument("--out", default="results/extra_losses")
    ap.add_argument("--table-out", default="../paper")
    ap.add_argument("--skip-dcc", action="store_true")
    ap.add_argument("--skip-trackers", action="store_true")
    ap.add_argument("--with-spdsru", action="store_true")
    ap.add_argument("--tables-only", action="store_true",
                    help="rebuild the two .tex fragments from the saved csvs")
    args = ap.parse_args()
    out = Path(args.out)
    horizons = tuple(args.horizons)
    if args.tables_only:
        df = pd.read_csv(out / "frobenius.csv")
        ec = pd.read_csv(out / "engle_colacito.csv")
        write_frob_table(df, Path(args.table_out) / "table_v2_frobenius.tex", horizons)
        write_ec_table(ec, Path(args.table_out) / "table_v2_ec.tex")
        print("tables rebuilt from csv")
        return

    import torch
    from ngf.baselines import (dcc_forecast, dcc_nl_forecast, ewma_forecast,
                               har_drd_forecast, ledoit_wolf_forecast,
                               spdsru_forecast, subspace_tracker_forecast)
    from ngf.data import load_store
    from ngf.evaluation import dm_test
    from ngf.model import NGF
    from ngf.train import ngf_forecasts, splits
    from ngf2.config import load_config, save_config_snapshot
    from ngf2.train import build_model, fusion_forecasts

    def load_v2(cfg_path, res_dir, store, seeds, N):
        cfg = load_config(cfg_path)
        fcs = []
        for s in seeds:
            m = build_model(N, cfg, seed=s)
            m.load_state_dict(torch.load(Path(res_dir) / f"v2_seed{s}.pth", map_location="cpu"))
            fc, _ = fusion_forecasts(m, store, cfg)
            fcs.append(fc)
        return fcs

    cfg = load_config(args.fc_config, horizons=args.horizons)
    out.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out))
    v1 = Path(args.v1_dir)

    store = load_store(cfg["rcov_store"])
    Sig = store[cfg["rcov_estimator"]]
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)
    test_idx = np.arange(va_end, T)
    bpy = cfg["blocks_per_session"] * 250

    # ── forecasters: label -> list of forecast dicts (one per seed) ──────
    F = {}
    print("NGF-FC (joint) from checkpoints ...")
    F["NGF-FC"] = load_v2(args.fc_config, args.fc_dir, store, cfg["seeds"], N)
    print("NGF-FC (frozen) from checkpoints ...")
    F["NGF-FC (frozen)"] = load_v2(args.frozen_config, args.frozen_dir, store, cfg["seeds"], N)
    print("NGF (Stage-1) from checkpoints ...")
    fcs = []
    for s in cfg["seeds"]:
        m = NGF(N, cfg["k"], cfg).double()
        m.load_state_dict(torch.load(v1 / f"ngf_seed{s}.pth", map_location="cpu"))
        fc, _ = ngf_forecasts(m, store, cfg)
        fcs.append(fc)
    F["NGF"] = fcs
    F["EWMA"] = [ewma_forecast(Sig, cfg["ewma_lambda"], horizons)]
    F["Ledoit-Wolf"] = [ledoit_wolf_forecast(Sig, cfg["lw_window"], horizons)]
    F["HAR-DRD"] = [har_drd_forecast(Sig, va_end, tuple(cfg["har_lags"]), horizons)]
    if not args.skip_dcc:
        print("DCC-GARCH / DCC-NL ...")
        F["DCC-GARCH"] = [dcc_forecast(store["block_ret"], va_end, horizons)]
        F["DCC-NL"] = [dcc_nl_forecast(store["block_ret"], va_end, horizons)]
    if not args.skip_trackers:
        params = {}
        sj = v1 / "summary.json"
        if sj.exists():
            params = json.loads(sj.read_text()).get("tracker_params", {})
        for method, name in [("grouse", "GROUSE"), ("petrels", "PETRELS")]:
            grid = [params[name]] if name in params else cfg.get(f"{method}_param_grid")
            fc, _ = subspace_tracker_forecast(Sig, cfg["k"], tr_end, va_end, method,
                                              ewma_lam=cfg["ewma_lambda"],
                                              param_grid=grid, horizons=horizons)
            F[name] = [fc]
    if args.with_spdsru:
        fcs = []
        for s in cfg["seeds"]:
            print(f"SPD-SRU seed {s} ...")
            fc, _ = spdsru_forecast(Sig, tr_end, va_end, cfg, seed=s, horizons=horizons)
            fcs.append(fc)
        F["SPD-SRU"] = fcs

    # ── Frobenius loss ───────────────────────────────────────────────────
    rows = []
    fro = {}
    for h in horizons:
        for label, fcs in F.items():
            ser = np.nanmean(np.stack([frob_series(fc[h], Sig, test_idx) for fc in fcs]), axis=0)
            fro[(label, h)] = ser
        ew = fro[("EWMA", h)]
        for label in F:
            ser = fro[(label, h)]
            stat, p, diff = dm_test(ser, ew, h=h) if label != "EWMA" else (np.nan, np.nan, 0.0)
            rows.append({"model": label, "horizon": h, "frobenius": float(np.nanmean(ser)),
                         "dm_vs_ewma": stat, "p_vs_ewma": p})
            pd.DataFrame({"t": test_idx, "frobenius": ser}).to_csv(
                out / f"frobenius_{label.replace(' ', '_').replace('/', '-')}_h{h}.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "frobenius.csv", index=False)
    write_frob_table(df, Path(args.table_out) / "table_v2_frobenius.tex", horizons)

    # ── Engle-Colacito on GMV variances (h = 1) ──────────────────────────
    gv = {}
    for label, fcs in F.items():
        gv[label] = np.nanmean(np.stack([gmv_var_series(fc[1], Sig, test_idx) for fc in fcs]), axis=0)
        pd.DataFrame({"t": test_idx, "gmv_var": gv[label]}).to_csv(
            out / f"gmvvar_{label.replace(' ', '_').replace('/', '-')}_h1.csv", index=False)
    pairs = [("NGF-FC", "EWMA"), ("NGF-FC", "Ledoit-Wolf"), ("NGF-FC (frozen)", "EWMA"),
             ("NGF-FC (frozen)", "Ledoit-Wolf"), ("NGF", "EWMA"), ("EWMA", "Ledoit-Wolf")]
    if "SPD-SRU" in F:
        pairs.append(("NGF-FC", "SPD-SRU"))
    ec_rows = []
    for a, b in pairs:
        stat, p, diff = dm_test(gv[a], gv[b], h=1)
        ec_rows.append({"A": a, "B": b,
                        "var_A_ann": float(np.nanmean(gv[a]) * bpy),
                        "var_B_ann": float(np.nanmean(gv[b]) * bpy),
                        "diff_ann": float(diff * bpy), "ec_stat": stat, "p": p})
    ec = pd.DataFrame(ec_rows)
    ec.to_csv(out / "engle_colacito.csv", index=False)
    write_ec_table(ec, Path(args.table_out) / "table_v2_ec.tex")
    print(df.round(6).to_string())
    print(ec.round(5).to_string())
    print(f"-> {out}/frobenius.csv, {out}/engle_colacito.csv; tables in {args.table_out}")


if __name__ == "__main__":
    main()
