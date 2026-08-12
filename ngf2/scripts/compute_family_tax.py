#!/usr/bin/env python3
"""Price the candidate v2 families before training anything.

For the reference forecaster (EWMA, the v1 winner at the block horizon),
computes the family tax of:
  - Pi_k for k = 2..6            (reproduces the v1 floor table)
  - Pi_3 + band(b), b = 1..N-1   (bandwidth sweep)
  - Pi_3 + sector-block          (the pre-registered mask)
  - identity                     (the FC family: tax = 0 by construction)
at both horizons, with DM tests of mapped vs unmapped forecasts.

This is the paper's design input (v2 Table II): it measures how much of
the compression tax each enrichment recovers, by forward passes alone.

Usage:
    python scripts/compute_family_tax.py [--config CONFIG.yaml]
        [--tag family_tax] [--ks 2 3 4 5 6] [--k-band 3]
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
from ngf.train import splits

from ngf2.banded import band_mask, sector_mask
from ngf2.config import load_config, save_config_snapshot
from ngf2.diagnostics import family_tax, pi_k_band_map, pi_k_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default="family_tax")
    ap.add_argument("--estimator", default=None)
    ap.add_argument("--ks", type=int, nargs="*", default=[2, 3, 4, 5, 6])
    ap.add_argument("--k-band", type=int, default=None,
                    help="rank of the factored part in the banded family "
                         "(default: config k)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    est = args.estimator or cfg["rcov_estimator"]
    k_band = args.k_band or cfg["k"]
    out_dir = Path(cfg["results_dir"]) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out_dir))

    store = load_store(cfg["rcov_store"])
    Sig = store[est]
    T, N, _ = Sig.shape
    _, va_end = splits(T, cfg)
    test_idx = np.arange(va_end, T)
    horizons = tuple(cfg["horizons"])
    ew = ewma_forecast(Sig, cfg["ewma_lambda"], horizons)
    print(f"T={T} | test={len(test_idx)} | estimator={est} | "
          f"reference=EWMA(lambda={cfg['ewma_lambda']})")

    rows = []

    def add(name, map_fn, h):
        r = family_tax(ew[h], Sig, test_idx, map_fn, h=h)
        rows.append({"family": name, "horizon": h,
                     "qlike_ref": r["mean_qlike_ref"],
                     "qlike_mapped": r["mean_qlike_mapped"],
                     "tax": r["tax"], "dm_stat": r["dm_stat_mapped_vs_ref"],
                     "dm_p": r["dm_p"]})
        print(f"  h={h} {name:26s} tax={r['tax']:+.4f} "
              f"(DM {r['dm_stat_mapped_vs_ref']:+.2f}, p={r['dm_p']:.3f})")

    for h in horizons:
        add("identity (full cone)", lambda H: H, h)
        for k in args.ks:
            add(f"Pi_{k}", lambda H, k=k: pi_k_map(H, k), h)
        for b in range(1, N):
            mask = band_mask(N, b)
            add(f"Pi_{k_band}+band({b})",
                lambda H, m=mask: pi_k_band_map(H, k_band, m), h)
        smask = sector_mask(cfg["sector_labels"])
        add(f"Pi_{k_band}+sector",
            lambda H, m=smask: pi_k_band_map(H, k_band, m), h)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "family_tax.csv", index=False)
    print(f"\nFamily-tax table -> {out_dir / 'family_tax.csv'}")


if __name__ == "__main__":
    main()
