#!/usr/bin/env python3
"""Panel B rank-repair diagnostic (supplement S-VIII).

For each Panel B rank tag (k=3 pre-registered = tag 'main'; k in
{2,4,5,6} = diagnosis tags), computes the DM statistic of that rank's
NGF against its own compressed-EWMA reference Pi_k(EWMA) — the
decision quantity of the diagnostic-guided repair: did refitting the
rank the diagnostic pointed at bring the dynamics back to the
reference level?

Writes results/panelB/diagnostics/rank_repair.csv; table emitted by
make_tables.py (table_panelb).

Usage: python scripts/panelb_rank_repair.py
           [--config configs/panel_b.yaml]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import ewma_forecast
from ngf.config import load_config
from ngf.data import load_store
from ngf.evaluation import dm_test
from ngf.state import decompose, qlike, reconstruct
from ngf.train import splits

TAGS = [("main", 3), ("k2", 2), ("k4", 4), ("k5", 5), ("k6", 6)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/panel_b.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = Path(cfg["results_dir"])
    store = load_store(cfg["rcov_store"])
    Sig_np = store[cfg["rcov_estimator"]]
    T = len(Sig_np)
    _, va_end = splits(T, cfg)
    test_idx = np.arange(va_end, T)
    ew = ewma_forecast(Sig_np, cfg["ewma_lambda"], tuple(cfg["horizons"]))
    rows = []
    for tag, k in TAGS:
        for h in cfg["horizons"]:
            f = base / tag / f"qlike_NGF_h{h}.csv"
            if not f.exists():
                continue
            ngf = pd.read_csv(f)
            lut = dict(zip(ngf["t"].values, ngf["qlike"].values))
            fc = ew[h]
            valid = np.array([t for t in test_idx
                              if not np.any(np.isnan(fc[t]))])
            H = torch.as_tensor(fc[valid], dtype=torch.float64)
            S = torch.as_tensor(Sig_np[valid], dtype=torch.float64)
            s = decompose(H, k, cfg["eig_floor"], cfg["resid_floor"])
            q_comp = qlike(reconstruct(s), S).numpy()
            q_ngf = np.array([lut.get(t, np.nan) for t in valid])
            st, p, _ = dm_test(q_ngf, q_comp, h=h)
            # per-seed mean +- sd for the NGF column
            pk = base / tag / f"ngf_qlike_h{h}_per_seed.npy"
            sd = np.nan
            if pk.exists():
                sm = np.nanmean(np.load(pk), axis=1)
                sd = float(sm.std(ddof=0))
            rows.append({"tag": tag, "k": k, "horizon": h,
                         "ngf_mean": float(np.nanmean(q_ngf)),
                         "ngf_seed_sd": sd,
                         "pi_k_ewma": float(np.mean(q_comp)),
                         "gap_to_ref": float(np.nanmean(q_ngf)
                                             - np.mean(q_comp)),
                         "dm_vs_ref": float(st), "p": float(p)})
            print(f"k={k} h={h}: NGF {np.nanmean(q_ngf):.4f} vs "
                  f"Pi_{k}(EWMA) {np.mean(q_comp):.4f} -> "
                  f"DM {st:+.2f} p={p:.4g}")
    out = base / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "rank_repair.csv", index=False)
    print(f"-> {out / 'rank_repair.csv'}")


if __name__ == "__main__":
    main()
