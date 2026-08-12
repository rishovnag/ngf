#!/usr/bin/env python3
"""Price the combination headroom: how much margin is still extractable
from a static convex combination of the existing forecasters, before any
new architecture is built.

Fits simplex weights w (softmax-parameterized, Adam) minimizing mean
QLIKE of the blended forecast H_t(w) = sum_m w_m H^m_t on the
VALIDATION region, then scores the frozen weights on the TEST region
(the feasible combination). Also fits weights directly on TEST — the
hindsight optimum, an upper bound for any static combination, reported
as a diagnostic ceiling, not a forecaster. Both are PD by construction
(convex combinations in the cone).

Components (all recomputed from the frozen store and released
checkpoints; forecasts, not loss series — QLIKE is nonlinear):
  NGF-FC (seed-ensemble mean of the 5 released v2 checkpoints)
  v1 NGF (seed-ensemble mean of the 5 released v1 checkpoints)
  EWMA, Ledoit-Wolf, GROUSE, PETRELS (tracker params from the frozen
  v1 selection, default 300 / 0.995)
SPD-SRU is omitted by default (its forecasts require retraining; pass
--include-spdsru to train and include it — relevant mainly at h = 5).

Usage (repo root):
    python scripts/price_headroom.py [--config configs/panel_a_fc.yaml]
        [--horizons 1 5] [--fc-dir results/fc_main]
        [--v1-dir ../results/main_v3] [--out results/headroom]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import (ewma_forecast, ledoit_wolf_forecast,
                           subspace_tracker_forecast)
from ngf.data import load_store
from ngf.evaluation import dm_test, qlike_series
from ngf.model import NGF
from ngf.train import ngf_forecasts, splits
from ngf2.config import load_config, save_config_snapshot
from ngf2.train import build_model, fusion_forecasts

DTYPE = torch.float64


def seed_ensemble(fc_list, horizons):
    """Mean forecast over seeds (convex combination in the cone -> PD)."""
    out = {}
    for h in horizons:
        out[h] = np.nanmean(np.stack([fc[h] for fc in fc_list]), axis=0)
    return out


def fit_weights(H, S, n_steps=800, lr=0.05, seed=0):
    """H: (T, M, N, N) component forecasts; S: (T, N, N) targets.
    Returns simplex weights (M,) minimizing mean QLIKE of the blend."""
    torch.manual_seed(seed)
    Ht = torch.as_tensor(H, dtype=DTYPE)
    St = torch.as_tensor(S, dtype=DTYPE)
    M = Ht.shape[1]
    theta = torch.zeros(M, dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    N = Ht.shape[-1]
    Ls = torch.linalg.cholesky(St)
    logdet_S = 2.0 * torch.log(
        torch.diagonal(Ls, dim1=-2, dim2=-1)).sum(-1)
    best = (np.inf, None)
    for it in range(n_steps):
        w = torch.softmax(theta, 0)
        Hb = torch.einsum("m,tmij->tij", w, Ht)
        L = torch.linalg.cholesky(Hb)
        HinvS = torch.cholesky_solve(St, L)
        trace = torch.diagonal(HinvS, dim1=-2, dim2=-1).sum(-1)
        logdet_H = 2.0 * torch.log(
            torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        loss = (trace - (logdet_S - logdet_H) - N).mean()
        if loss.item() < best[0]:
            best = (loss.item(), w.detach().numpy().copy())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 5])
    ap.add_argument("--fc-dir", default="results/fc_main")
    ap.add_argument("--v1-dir", default="../results/main_v3")
    ap.add_argument("--out", default="results/headroom")
    ap.add_argument("--grouse-param", type=float, default=300.0)
    ap.add_argument("--petrels-param", type=float, default=0.995)
    ap.add_argument("--include-spdsru", action="store_true")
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
    print(f"T={T} | val=[{tr_end},{va_end}) test=[{va_end},{T}) | "
          f"horizons={horizons}")

    # ── Component forecasts ──────────────────────────────────────────────
    comps = {}
    print("EWMA / Ledoit-Wolf ...")
    comps["EWMA"] = ewma_forecast(Sig, cfg["ewma_lambda"], horizons)
    comps["Ledoit-Wolf"] = ledoit_wolf_forecast(Sig, cfg["lw_window"],
                                                horizons)
    for method, name, param in [("grouse", "GROUSE", args.grouse_param),
                                ("petrels", "PETRELS",
                                 args.petrels_param)]:
        print(f"{name} (param={param}) ...")
        fc, _ = subspace_tracker_forecast(
            Sig, cfg["k"], tr_end, va_end, method,
            ewma_lam=cfg["ewma_lambda"], param_grid=[param],
            horizons=horizons)
        comps[name] = fc
    print("v1 NGF (5-seed ensemble) ...")
    v1_fcs = []
    for s in cfg["seeds"]:
        m = NGF(N, cfg["k"], cfg).double()
        m.load_state_dict(torch.load(Path(args.v1_dir) / f"ngf_seed{s}.pth",
                                     map_location="cpu"))
        fc, _ = ngf_forecasts(m, store, cfg)
        v1_fcs.append(fc)
        print(f"  seed {s} done")
    comps["v1 NGF (ens)"] = seed_ensemble(v1_fcs, horizons)
    print("NGF-FC (5-seed ensemble) ...")
    fc_cfg = load_config(args.config, variant="fc", horizons=args.horizons)
    fc_fcs = []
    for s in cfg["seeds"]:
        m = build_model(N, fc_cfg, seed=s)
        m.load_state_dict(torch.load(Path(args.fc_dir) / f"v2_seed{s}.pth",
                                     map_location="cpu"))
        fc, _ = fusion_forecasts(m, store, fc_cfg)
        fc_fcs.append(fc)
        print(f"  seed {s} done")
    comps["NGF-FC (ens)"] = seed_ensemble(fc_fcs, horizons)
    if args.include_spdsru:
        from ngf.baselines import spdsru_forecast
        print("SPD-SRU (training 5 seeds — slow) ...")
        su = []
        for s in cfg["seeds"]:
            fc, _ = spdsru_forecast(Sig, tr_end, va_end, cfg, seed=s,
                                    horizons=horizons)
            su.append(fc)
        comps["SPD-SRU (ens)"] = seed_ensemble(su, horizons)

    names = list(comps.keys())
    rows = []
    for h in horizons:
        # common valid mask
        valid = np.ones(T, dtype=bool)
        for n in names:
            valid &= ~np.isnan(comps[n][h]).any(axis=(1, 2))
        val_idx = np.arange(tr_end, va_end)[valid[tr_end:va_end]]
        test_idx = np.arange(va_end, T)[valid[va_end:]]
        Hval = np.stack([comps[n][h][val_idx] for n in names], axis=1)
        Htst = np.stack([comps[n][h][test_idx] for n in names], axis=1)
        print(f"\nh={h}: fitting on {len(val_idx)} val blocks, "
              f"{len(test_idx)} test blocks")
        w_val, q_val = fit_weights(Hval, Sig[val_idx])
        w_tst, q_tst_fit = fit_weights(Htst, Sig[test_idx])
        # score the val-fitted (feasible) blend on test
        Hb = np.einsum("m,tmij->tij", w_val, Htst)
        blend_fc = np.full((T, N, N), np.nan)
        blend_fc[test_idx] = Hb
        loss_blend = qlike_series(blend_fc, Sig, test_idx)
        q_blend = float(np.nanmean(loss_blend))
        # references on the same test blocks
        refs = {}
        for n in names:
            refs[n] = qlike_series(comps[n][h], Sig, test_idx)
        dm_fc = dm_test(loss_blend, refs["NGF-FC (ens)"], h=h)
        dm_ew = dm_test(loss_blend, refs["EWMA"], h=h)
        print(f"  feasible blend (val-fit): test QLIKE {q_blend:.4f}")
        print(f"  hindsight blend (test-fit): {q_tst_fit:.4f}")
        print(f"  components on test: " + ", ".join(
            f"{n} {np.nanmean(refs[n]):.4f}" for n in names))
        print(f"  weights (val-fit):  " + ", ".join(
            f"{n} {w:.3f}" for n, w in zip(names, w_val)))
        print(f"  weights (test-fit): " + ", ".join(
            f"{n} {w:.3f}" for n, w in zip(names, w_tst)))
        print(f"  DM blend vs NGF-FC: {dm_fc[0]:+.2f} (p={dm_fc[1]:.3f}) "
              f"| vs EWMA: {dm_ew[0]:+.2f} (p={dm_ew[1]:.3f})")
        row = {"horizon": h, "n_val": len(val_idx), "n_test": len(test_idx),
               "blend_val_qlike": q_val,
               "blend_test_qlike_valfit": q_blend,
               "blend_test_qlike_hindsight": q_tst_fit,
               "dm_blend_vs_fc": dm_fc[0], "p_blend_vs_fc": dm_fc[1],
               "dm_blend_vs_ewma": dm_ew[0], "p_blend_vs_ewma": dm_ew[1]}
        for n, wv, wt in zip(names, w_val, w_tst):
            row[f"w_val::{n}"] = wv
            row[f"w_test::{n}"] = wt
            row[f"test_qlike::{n}"] = float(np.nanmean(refs[n]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "headroom.csv", index=False)
    print(f"\n-> {out_dir}/headroom.csv")


if __name__ == "__main__":
    main()
