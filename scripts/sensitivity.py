#!/usr/bin/env python3
"""Robustness checks behind the paper's inference claims:

1. MCS block-length sensitivity (supplement): rerun the sub-period MCS
   at block lengths {5, 25, 50, 100} — daily structure is 5 blocks, the
   headline design uses 25 — and record every model's elimination
   p-value under each. Answers "is the degenerate MCS an artifact of
   the block length?"
2. Per-seed DM ranges for the statistical ties (Sec. VI-E): the
   headline DM statistics run on the seed-mean loss series; for the
   models within seed noise of NGF (GROUSE, PETRELS, SPD-SRU) this
   reports the min/max DM statistic when each NGF seed's series is
   tested individually against the (deterministic or seed-mean)
   baseline series.

Writes results/{tag}/sensitivity_mcs.csv and sensitivity_dm.csv;
tables emitted by make_tables.py.

Usage: python scripts/sensitivity.py [--tag main_v3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ngf.config import load_config
from ngf.evaluation import dm_test, mcs

MODELS = ["NGF", "EWMA", "DCC-GARCH", "DCC-NL", "HAR-DRD", "Ledoit-Wolf",
          "Geodesic RW/drift", "GROUSE", "PETRELS", "SPD-SRU",
          "Euclidean vech-GRU"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="YAML config override (e.g. configs/panel_b.yaml)")
    ap.add_argument("--tag", default="main_v3")
    ap.add_argument("--block-lens", type=int, nargs="*",
                    default=[5, 25, 50, 100])
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = Path(cfg["results_dir"]) / args.tag

    series = {}
    for m in MODELS:
        f = base / f"qlike_{m.replace('/', '-').replace(' ', '_')}_h1.csv"
        if f.exists():
            series[m] = pd.read_csv(f)["qlike"].values
    n = len(next(iter(series.values())))
    edges = np.linspace(0, n, cfg["n_subperiods"] + 1).astype(int)

    # ── 1. MCS block-length sensitivity ─────────────────────────────────
    rows = []
    for bl in args.block_lens:
        for sp in range(cfg["n_subperiods"]):
            sl = slice(edges[sp], edges[sp + 1])
            surv, pvals = mcs({m: s[sl] for m, s in series.items()},
                              cfg["mcs_alpha"], cfg["mcs_bootstrap"], bl)
            for m, pv in pvals.items():
                rows.append({"block_len": bl, "subperiod": sp + 1,
                             "model": m, "mcs_p": pv,
                             "in_mcs": m in surv})
        kept = pd.DataFrame(rows)
        k = kept[(kept.block_len == bl) & kept.in_mcs]
        print(f"block_len {bl}: survivors "
              + "; ".join(f"sp{sp}: "
                          + ",".join(k[k.subperiod == sp]["model"])
                          for sp in range(1, cfg["n_subperiods"] + 1)))
    pd.DataFrame(rows).to_csv(base / "sensitivity_mcs.csv", index=False)

    # ── 2. Per-seed DM ranges for the ties ──────────────────────────────
    rows = []
    per_seed = {}
    for h in (1, 5):
        p = base / f"ngf_qlike_h{h}_per_seed.npy"
        if p.exists():
            per_seed[h] = np.load(p)
    for m in ("GROUSE", "PETRELS", "SPD-SRU"):
        for h in (1, 5):
            f = base / f"qlike_{m}_h{h}.csv"
            if not f.exists() or h not in per_seed:
                continue
            other = pd.read_csv(f)["qlike"].values
            stats = []
            for s in range(per_seed[h].shape[0]):
                st, pv, _ = dm_test(per_seed[h][s], other, h=h)
                stats.append(st)
            rows.append({"model": m, "horizon": h,
                         "dm_min": float(np.min(stats)),
                         "dm_max": float(np.max(stats)),
                         "dm_seed_mean_series": float(
                             dm_test(np.nanmean(per_seed[h], axis=0),
                                     other, h=h)[0])})
            print(f"{m} h={h}: per-seed DM range "
                  f"[{np.min(stats):+.2f}, {np.max(stats):+.2f}]")
    pd.DataFrame(rows).to_csv(base / "sensitivity_dm.csv", index=False)
    print(f"-> {base}/sensitivity_mcs.csv, sensitivity_dm.csv")


if __name__ == "__main__":
    main()
