#!/usr/bin/env python3
"""Model confidence sets of the paper: the sets of
scripts/combination_analysis.py recomputed without the GROUSE tracker
fitted to the deseasonalized covariance.

On the deseasonalized covariance GROUSE produces a small number of
near-singular forecasts (one test QLIKE of 6,081 on Panel A and of 2.07
million on Panel C). A loss of that size dominates the variance of every
loss differential that involves the set average, so the tracker is never
eliminated and it weakens the test for every other model. The paper
reports its loss and leaves it out of the confidence sets; the sets that
include it remain in mcs.csv.

Reads {results_dir}/combinations/{mcs.csv, losses_h{h}.csv} and writes
mcs_paper.csv there, with the same columns and the same design: T_max
statistic, circular block bootstrap, full test sample and chronological
sub-periods, single forecasters only and with the combinations.

    python scripts/paper_mcs.py --config configs/panel_a.yaml
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ngf.config import load_config
from ngf.evaluation import mcs

EXCLUDED = ("GROUSE (seasonal)",)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    c = Path(cfg["results_dir"]) / "combinations"
    stored = pd.read_csv(c / "mcs.csv")
    rows, t0 = [], time.time()
    for h in sorted(stored.horizon.unique()):
        L = pd.read_csv(c / f"losses_h{h}.csv")
        n = len(L)
        edges = np.linspace(0, n, cfg["n_subperiods"] + 1).astype(int)
        windows = [("full", slice(0, n))] + [
            (f"SP{i + 1}", slice(edges[i], edges[i + 1]))
            for i in range(cfg["n_subperiods"])]
        for design in stored.design.unique():
            sel = stored[(stored.design == design) & (stored.horizon == h)
                         & (stored.window == "full")]
            members = [s for s in sel.series if s not in EXCLUDED]
            kind = dict(zip(sel.series, sel.kind))
            for wname, sl in windows:
                surv, pv = mcs({m: L[m].to_numpy()[sl] for m in members},
                               cfg["mcs_alpha"], cfg["mcs_bootstrap"],
                               cfg["mcs_block_len"])
                for m in members:
                    rows.append({"design": design, "horizon": h,
                                 "window": wname, "series": m,
                                 "kind": kind[m],
                                 "qlike": float(np.nanmean(L[m].to_numpy()[sl])),
                                 "mcs_p": pv.get(m, np.nan),
                                 "in_mcs": m in surv})
                print(f"  h={h} {design} {wname}: {len(surv)} of "
                      f"{len(members)} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(c / "mcs_paper.csv", index=False)
    print(f"-> {c / 'mcs_paper.csv'}")


if __name__ == "__main__":
    main()
