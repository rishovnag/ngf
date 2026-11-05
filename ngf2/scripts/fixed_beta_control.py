#!/usr/bin/env python3
"""Fixed-blend control for the mechanism audit (disclosed post hoc).

The trained gate is nearly constant, so the natural control is the
estimator with NO gate parameters at all: H = (1-beta) * Sigma(s_pred)
+ beta * A with beta a fixed constant and gamma frozen at 1 - lambda.
With the backbone frozen at the published Stage-1 checkpoints and the
linear anchor held flat over horizons, this is exactly the per-seed
convex blend of the frozen v1 NGF forecasts with the RiskMetrics EWMA
forecasts -- forward passes only, nothing trained.

Reports, per horizon: test QLIKE at beta = 0.5, at the
validation-selected beta from a 0.025 grid, the full sweep, and DM of
the selected control against the trained NGF-FC loss series and EWMA.
The DM statistics quoted in Section 7.5 of the manuscript are written to
fixed_beta_dm{suffix}.csv and the per-block test loss series of the two
controls to fixed_beta_losses{suffix}.csv, so that every reported
statistic has a stored source (pass --suffix _panelB for Panel B).

Usage (ngf2 root):
    python scripts/fixed_beta_control.py [--config CONFIG.yaml]
        [--v1-dir ../results/main_v3] [--fc-dir results/fc_main]
        [--out results/fixed_beta]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import ewma_forecast
from ngf.data import load_store
from ngf.evaluation import dm_test, qlike_series
from ngf.model import NGF
from ngf.train import ngf_forecasts, splits
from ngf2.config import load_config, save_config_snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 5])
    ap.add_argument("--v1-dir", default="../results/main_v3")
    ap.add_argument("--fc-dir", default="results/fc_main")
    ap.add_argument("--out", default="results/fixed_beta")
    ap.add_argument("--suffix", default="",
                    help="appended to every output file name, e.g. _panelB")
    ap.add_argument("--anchor", default="ewma", choices=["ewma", "diurnal"],
                    help="ewma: RiskMetrics lambda=0.94 (paper); diurnal: EWMA on "
                         "block-phase-deseasonalized RCOV (phase factors from the "
                         "training region), lambda selected on validation")
    args = ap.parse_args()
    cfg = load_config(args.config, horizons=args.horizons)
    horizons = tuple(args.horizons)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out_dir))

    store = load_store(cfg["rcov_store"])
    Sig = store[cfg["rcov_estimator"]]
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)
    val_idx = np.arange(tr_end, va_end)
    test_idx = np.arange(va_end, T)
    ew = ewma_forecast(Sig, cfg["ewma_lambda"], horizons)
    if args.anchor == "diurnal":
        # Zero-parameter seasonal adjustment: s_b = mean trace in block
        # position b over the training region / overall training mean.
        bid = store["block_id"]
        tot = np.trace(Sig, axis1=1, axis2=2)
        trm = np.arange(T) < tr_end
        s_b = np.array([tot[trm & (bid == b)].mean() for b in range(cfg["blocks_per_session"])])
        s_b = s_b / tot[trm].mean()
        fac = s_b[bid]
        ew = {}
        for h in horizons:
            best = None
            for lam in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97):
                raw = ewma_forecast(Sig / fac[:, None, None], lam, (h,))[h]
                F = raw * fac[:, None, None]          # rescale by the target block's factor
                v = np.nanmean(qlike_series(F, Sig, val_idx))
                if best is None or v < best[0]:
                    best = (v, lam, F)
            ew[h] = best[2]
            print(f"diurnal anchor h={h}: lambda={best[1]} (val {best[0]:.4f}); "
                  f"phase factors {np.round(s_b, 3)}")

    print("v1 NGF forecasts per seed ...")
    seed_fcs = []
    for s in cfg["seeds"]:
        m = NGF(N, cfg["k"], cfg).double()
        m.load_state_dict(torch.load(
            Path(args.v1_dir) / f"ngf_seed{s}.pth", map_location="cpu"))
        fc, _ = ngf_forecasts(m, store, cfg)
        seed_fcs.append(fc)
        print(f"  seed {s} done")

    betas = np.round(np.arange(0.0, 1.0001, 0.025), 3)
    rows, dm_rows, loss_cols = [], [], {}
    for h in horizons:
        fc_csv = Path(args.fc_dir) / f"qlike_NGF-FC_h{h}.csv"
        fc_loss = (pd.read_csv(fc_csv)["qlike"].to_numpy()
                   if fc_csv.exists() else None)
        ew_loss_test = qlike_series(ew[h], Sig, test_idx)
        sweep = []
        for b in betas:
            val_ls, test_ls = [], []
            for fc in seed_fcs:
                Hb = (1.0 - b) * fc[h] + b * ew[h]
                val_ls.append(qlike_series(Hb, Sig, val_idx))
                test_ls.append(qlike_series(Hb, Sig, test_idx))
            sweep.append({
                "beta": b,
                "val": float(np.nanmean(np.stack(val_ls))),
                "test": float(np.nanmean(np.stack(test_ls))),
                "test_series": np.nanmean(np.stack(test_ls), axis=0)})
        sv = pd.DataFrame([{k: r[k] for k in ("beta", "val", "test")}
                           for r in sweep])
        sv["horizon"] = h
        rows.append(sv)
        best = min(sweep, key=lambda r: r["val"])
        half = next(r for r in sweep if abs(r["beta"] - 0.5) < 1e-9)
        print(f"\nh={h}: beta*={best['beta']:.3f} (val {best['val']:.4f}) "
              f"-> test {best['test']:.4f} | beta=0.5 test {half['test']:.4f}"
              f" | EWMA test {np.nanmean(ew_loss_test):.4f}")
        for tag, r in (("beta*", best), ("beta=0.5", half)):
            s_ew, p_ew, _ = dm_test(r["test_series"], ew_loss_test, h=h)
            line = f"  {tag}: DM vs anchor({args.anchor}) {s_ew:+.2f} (p={p_ew:.4f})"
            rec = {"horizon": h, "control": tag, "beta": r["beta"],
                   "test_qlike": r["test"], "ewma_test_qlike": float(np.nanmean(ew_loss_test)),
                   "dm_vs_ewma": s_ew, "p_vs_ewma": p_ew,
                   "dm_vs_ngffc": np.nan, "p_vs_ngffc": np.nan}
            if fc_loss is not None:
                s_fc, p_fc, _ = dm_test(r["test_series"], fc_loss, h=h)
                line += f" | DM vs trained NGF-FC {s_fc:+.2f} (p={p_fc:.4f})"
                rec.update({"dm_vs_ngffc": s_fc, "p_vs_ngffc": p_fc})
            print(line)
            dm_rows.append(rec)
            loss_cols[f"h{h}_{tag}"] = r["test_series"]
    suf = args.suffix
    pd.concat(rows).to_csv(out_dir / f"fixed_beta_sweep{suf}.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out_dir / f"fixed_beta_dm{suf}.csv", index=False)
    losses = pd.DataFrame(loss_cols)
    losses.insert(0, "t", test_idx)
    losses.to_csv(out_dir / f"fixed_beta_losses{suf}.csv", index=False)
    print(f"\n-> {out_dir}/fixed_beta_sweep{suf}.csv, fixed_beta_dm{suf}.csv, "
          f"fixed_beta_losses{suf}.csv")


if __name__ == "__main__":
    main()
