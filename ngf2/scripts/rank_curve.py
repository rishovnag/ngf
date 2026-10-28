#!/usr/bin/env python3
"""Rank-k curve: how the oracle truncation loss, the compressed EWMA
reference, the Stage-1 filter and the frozen-recipe combination move
with the factor rank k.

Inputs (all released): results/ablation_k{k} and ../results/main_v3
(Stage-1 NGF per-seed QLIKE, k = 2..6), results/fc_frozen_k{k} and
results/fc_frozen (frozen-recipe NGF-FC per-seed QLIKE), the frozen
store (EWMA and its rank-k compression recomputed here), and
../results/diagnostics/repr_floor.csv (oracle loss). Nothing is typed
by hand.

Run first (ngf2 root, one line per k; each trains only gamma and the
combination weight on top of the Stage-1 k-ablation checkpoints):
    for k in 2 4 5 6; do
      python scripts/run_experiments.py --config configs/panel_a_fc_frozen_k$k.yaml \
          --tag fc_frozen_k$k --reuse-v1-losses ../results/main_v3
    done
Then:
    python scripts/rank_curve.py [--table-out ../paper]

Writes <table-out>/table_v2_rankcurve.tex and results/rank_curve/rank_curve.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import ewma_forecast
from ngf.data import load_store
from ngf.evaluation import qlike_series
from ngf.train import splits
from ngf2.config import load_config
from ngf2.diagnostics import pi_k_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/panel_a_fc_frozen.yaml")
    ap.add_argument("--v1-dir", default="../results/main_v3")
    ap.add_argument("--ablation-root", default="../results")
    ap.add_argument("--frozen-dir", default="results/fc_frozen")
    ap.add_argument("--out", default="results/rank_curve")
    ap.add_argument("--table-out", default="../paper")
    ap.add_argument("--ks", type=int, nargs="*", default=[2, 3, 4, 5, 6])
    args = ap.parse_args()
    cfg = load_config(args.config)
    horizons = tuple(cfg["horizons"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    store = load_store(cfg["rcov_store"])
    Sig = store[cfg["rcov_estimator"]]
    T, N, _ = Sig.shape
    _, va_end = splits(T, cfg)
    test_idx = np.arange(va_end, T)
    ew = ewma_forecast(Sig, cfg["ewma_lambda"], horizons)
    floor = pd.read_csv(Path(args.ablation_root) / "diagnostics" / "repr_floor.csv")
    floor = floor[(floor.estimator == cfg["rcov_estimator"]) & (floor.region == "test")]

    rows = []
    for k in args.ks:
        r = {"k": k,
             "oracle": float(floor[floor.k == k]["floor_qlike"].iloc[0])}
        for h in horizons:
            # compressed EWMA reference at rank k
            H = torch.as_tensor(ew[h][test_idx], dtype=torch.float64)
            ok = ~torch.isnan(H).flatten(1).any(1)
            Hk = torch.full_like(H, float("nan"))
            Hk[ok] = pi_k_map(H[ok], k)
            full = np.full_like(ew[h], np.nan)
            full[test_idx] = Hk.numpy()
            r[f"pi_ewma_h{h}"] = float(np.nanmean(qlike_series(full, Sig, test_idx)))
            # Stage-1 NGF at rank k (seed mean)
            d1 = Path(args.v1_dir) if k == cfg["k"] else Path(args.ablation_root) / f"ablation_k{k}"
            a = np.load(d1 / f"ngf_qlike_h{h}_per_seed.npy")
            r[f"ngf_h{h}"] = float(np.nanmean(a))
            # frozen-recipe combination at rank k (seed mean)
            d2 = Path(args.frozen_dir) if k == cfg["k"] else Path(args.frozen_dir + f"_k{k}")
            f = d2 / f"v2_qlike_h{h}_per_seed.npy"
            r[f"fc_h{h}"] = float(np.nanmean(np.load(f))) if f.exists() else np.nan
            r[f"ewma_h{h}"] = float(np.nanmean(qlike_series(ew[h], Sig, test_idx)))
        rows.append(r)
        print(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "rank_curve.csv", index=False)
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             "$k$ & $\\mathcal{F}_k$ & \\multicolumn{3}{c}{$h=1$} & \\multicolumn{3}{c}{$h=5$} \\\\",
             "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
             " & & $\\Pi_k(\\mathrm{EWMA})$ & NGF & NGF-FC (frozen) & $\\Pi_k(\\mathrm{EWMA})$ & NGF & NGF-FC (frozen) \\\\",
             "\\midrule"]
    for _, r in df.iterrows():
        cells = [f"{r['oracle']:.2f}"]
        for h in horizons:
            cells += [f"{r[f'pi_ewma_h{h}']:.3f}", f"{r[f'ngf_h{h}']:.3f}",
                      "---" if np.isnan(r[f'fc_h{h}']) else f"{r[f'fc_h{h}']:.3f}"]
        lines.append(f"{int(r['k'])} & " + " & ".join(cells) + " \\\\")
    lines += ["\\midrule",
              "EWMA & --- & " + " & ".join([f"{df['ewma_h1'].iloc[0]:.3f}", "", "",
                                             f"{df['ewma_h5'].iloc[0]:.3f}", "", ""]) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    tpath = Path(args.table_out) / "table_v2_rankcurve.tex"
    tpath.write_text("\n".join(lines) + "\n")
    print(f"-> {out / 'rank_curve.csv'}\n-> {tpath}")


if __name__ == "__main__":
    main()
