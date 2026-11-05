#!/usr/bin/env python3
"""Stage-3 model confidence set over the FULL benchmark set.

The headline MCS (results/fc_main/mcs_subperiods.csv) compares the
combined estimators with EWMA, Ledoit-Wolf and the five Stage-1 loss
series that run_experiments.py reused. This script re-runs the same
sequential MCS with every model of the paper's Table 1 as a fixed
competitor: the frozen Stage-1 series for DCC-GARCH, DCC-NL, HAR-DRD,
GROUSE, PETRELS, SPD-SRU, the Euclidean vech-GRU, the geodesic random
walk and NGF, plus the four Stage-3 estimators (NGF-FC joint, NGF-FC
frozen, NGF-FC+BR, NGF-BR). Nothing is re-estimated: every series is
read from the released results stores.

Two designs are run. (a) Per estimator: each Stage-3 estimator alone
against every benchmark (primary; the MCS tests equal predictive
ability and near-identical nested variants of one estimator would
otherwise eliminate each other on tiny-variance differences).
(b) Joint: all four Stage-3 estimators and every benchmark in one set.

Writes
  <out>/mcs_full.csv                  per-estimator design (a)
  <out>/mcs_joint.csv                 joint design (b)
  <table-out>/table_v2_mcs_full.tex   design (a), survivors in bold
  <table-out>/table_v2_mcs_joint.tex  design (b), survivors in bold
  <table-out>/table_v2_mcs_main.tex   design (a), NGF-FC and NGF-FC (frozen) blocks only

Usage (ngf2 root):
    python scripts/mcs_full.py [--v1-dir ../results/main_v3]
        [--fc-dir results/fc_main] [--frozen-dir results/fc_frozen]
        [--fcbr-dir results/fcbr_main] [--br-dir results/br_main]
        [--horizons 1 5] [--out results/mcs_full] [--table-out ../paper]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from ngf.evaluation import mcs
from ngf2.config import load_config

# (results directory argument, file stem in that directory, label in the table)
STAGE3 = [("fc_dir", "NGF-FC", "NGF-FC"),
          ("frozen_dir", "NGF-FC", "NGF-FC (frozen)"),
          ("fcbr_dir", "NGF-FC+BR", "NGF-FC+BR"),
          ("br_dir", "NGF-BR", "NGF-BR")]
REFS = [("fc_dir", "EWMA", "EWMA"), ("fc_dir", "Ledoit-Wolf", "Ledoit-Wolf")]
STAGE1 = ["DCC-GARCH", "DCC-NL", "HAR-DRD", "GROUSE", "PETRELS", "SPD-SRU",
          "Euclidean_vech-GRU", "Geodesic_RW-drift", "NGF"]


def read_series(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    return pd.Series(df["qlike"].to_numpy(), index=df["t"].to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--v1-dir", default="../results/main_v3")
    ap.add_argument("--fc-dir", default="results/fc_main")
    ap.add_argument("--frozen-dir", default="results/fc_frozen")
    ap.add_argument("--fcbr-dir", default="results/fcbr_main")
    ap.add_argument("--br-dir", default="results/br_main")
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 5])
    ap.add_argument("--out", default="results/mcs_full")
    ap.add_argument("--table-out", default="../paper")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dirs = {"fc_dir": Path(args.fc_dir), "frozen_dir": Path(args.frozen_dir),
            "fcbr_dir": Path(args.fcbr_dir), "br_dir": Path(args.br_dir)}
    v1 = Path(args.v1_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []        # all Stage-3 estimators in one set
    rows_sep = []    # one Stage-3 estimator at a time against every benchmark
    for h in args.horizons:
        series = {}
        for key, stem, label in STAGE3 + REFS:
            f = dirs[key] / f"qlike_{stem}_h{h}.csv"
            if f.exists():
                series[label] = read_series(f)
            else:
                print(f"  [skip] {f} not found")
        for stem in STAGE1:
            f = v1 / f"qlike_{stem}_h{h}.csv"
            if f.exists():
                series[f"v1:{stem.replace('_', ' ')}"] = read_series(f)
            else:
                print(f"  [skip] {f} not found")
        # align on the common test index
        idx = None
        for s in series.values():
            idx = s.index if idx is None else idx.intersection(s.index)
        idx = np.sort(np.asarray(idx))
        L = {m: s.loc[idx].to_numpy() for m, s in series.items()}
        print(f"h={h}: {len(L)} models on {len(idx)} common test blocks")
        edges = np.linspace(0, len(idx), cfg["n_subperiods"] + 1).astype(int)
        for sp in range(cfg["n_subperiods"]):
            sl = slice(edges[sp], edges[sp + 1])
            sub = {m: ls[sl] for m, ls in L.items()}
            surv, pv = mcs(sub, cfg["mcs_alpha"], cfg["mcs_bootstrap"],
                           cfg["mcs_block_len"])
            for m in L:
                rows.append({"horizon": h, "subperiod": sp + 1, "model": m,
                             "mcs_p": float(pv[m]), "in_mcs": m in surv})
            print(f"  SP{sp + 1} (joint set): survivors {surv}")
            # one Stage-3 estimator at a time: the MCS tests equal predictive
            # ability, and near-identical nested variants of one estimator
            # eliminate each other on tiny-variance differences; the
            # per-estimator sets avoid that and are the primary report.
            s3_labels = [lab for _, _, lab in STAGE3 if lab in sub]
            bench = {m: ls for m, ls in sub.items() if m not in s3_labels}
            for lab in s3_labels:
                one = {lab: sub[lab], **bench}
                surv1, pv1 = mcs(one, cfg["mcs_alpha"], cfg["mcs_bootstrap"],
                                 cfg["mcs_block_len"])
                for m in one:
                    rows_sep.append({"estimator": lab, "horizon": h,
                                     "subperiod": sp + 1, "model": m,
                                     "mcs_p": float(pv1[m]), "in_mcs": m in surv1})
                print(f"  SP{sp + 1} ({lab} vs benchmarks): survivors {surv1}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "mcs_joint.csv", index=False)
    dsep = pd.DataFrame(rows_sep)
    dsep.to_csv(out / "mcs_full.csv", index=False)

    # LaTeX fragment: rows = models, columns = (h, SP)
    order = [lab for _, _, lab in STAGE3 + REFS] + \
            [f"v1:{s.replace('_', ' ')}" for s in STAGE1]
    order = [m for m in order if m in set(df["model"])]
    hs = sorted(df["horizon"].unique())
    nsp = cfg["n_subperiods"]
    lines = ["\\begin{tabular}{l" + "c" * (nsp * len(hs)) + "}", "\\toprule"]
    head = "Model"
    for h in hs:
        head += " & \\multicolumn{%d}{c}{$h=%d$}" % (nsp, h)
    lines += [head + " \\\\"]
    cm = " ".join("\\cmidrule(lr){%d-%d}" % (2 + i * nsp, 1 + (i + 1) * nsp)
                  for i in range(len(hs)))
    lines += [cm, " & " + " & ".join(f"SP{s}" for _ in hs for s in range(1, nsp + 1))
              + " \\\\", "\\midrule"]
    for m in order:
        cells = []
        for h in hs:
            for s in range(1, nsp + 1):
                r = df[(df.model == m) & (df.horizon == h) & (df.subperiod == s)]
                p = float(r["mcs_p"].iloc[0])
                txt = f"{p:.3f}"
                cells.append("\\textbf{%s}" % txt if bool(r["in_mcs"].iloc[0]) else txt)
        lines.append(m.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tpath = Path(args.table_out) / "table_v2_mcs_joint.tex"
    tpath.parent.mkdir(parents=True, exist_ok=True)
    tpath.write_text("\n".join(lines) + "\n")

    # Per-estimator table: for each Stage-3 estimator, its own p-value and the
    # p-values of EWMA and the strongest Stage-1 competitors in that set.
    show = ["EWMA", "Ledoit-Wolf", "v1:SPD-SRU", "v1:GROUSE", "v1:PETRELS",
            "v1:NGF"]
    lines = ["\\begin{tabular}{ll" + "c" * (nsp * len(hs)) + "}", "\\toprule",
             head.replace("Model", "Estimator & Model") + " \\\\",
             " ".join("\\cmidrule(lr){%d-%d}" % (3 + i * nsp, 2 + (i + 1) * nsp)
                      for i in range(len(hs))),
             " & & " + " & ".join(f"SP{s}" for _ in hs for s in range(1, nsp + 1))
             + " \\\\", "\\midrule"]
    for est in [lab for _, _, lab in STAGE3 if lab in set(dsep["estimator"])]:
        first = True
        for m in [est] + [x for x in show if x in set(dsep["model"])]:
            cells = []
            for h in hs:
                for s in range(1, nsp + 1):
                    r = dsep[(dsep.estimator == est) & (dsep.model == m)
                             & (dsep.horizon == h) & (dsep.subperiod == s)]
                    p = float(r["mcs_p"].iloc[0])
                    txt = f"{p:.3f}"
                    cells.append("\\textbf{%s}" % txt if bool(r["in_mcs"].iloc[0]) else txt)
            lead = est.replace("_", "\\_") if first else ""
            first = False
            lines.append(f"{lead} & {m} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    tpath2 = Path(args.table_out) / "table_v2_mcs_full.tex"
    tpath2.write_text("\n".join(lines) + "\n")
    # Main-text version: the pre-specified headline (joint) and the
    # recommended (frozen) recipe only; the full table goes to the appendix.
    keep = ("NGF-FC", "NGF-FC (frozen)")
    main_lines, block = [], None
    for ln in lines:
        if ln.startswith("\\begin") or ln.startswith("\\toprule") or ln.startswith("Estimator") \
           or ln.startswith("\\cmidrule") or ln.startswith(" & & SP") or ln in ("\\midrule", "\\bottomrule", "\\end{tabular}"):
            main_lines.append(ln); continue
        lead = ln.split(" & ")[0].strip()
        if lead:
            block = lead
        if block in keep:
            main_lines.append(ln)
    # collapse doubled rules left by dropped blocks
    cleaned = []
    for ln in main_lines:
        if ln == "\\midrule" and cleaned and cleaned[-1] == "\\midrule":
            continue
        cleaned.append(ln)
    for i in range(len(cleaned) - 1, 0, -1):
        if cleaned[i] == "\\bottomrule" and cleaned[i - 1] == "\\midrule":
            del cleaned[i - 1]
    tpath3 = Path(args.table_out) / "table_v2_mcs_main.tex"
    tpath3.write_text("\n".join(cleaned) + "\n")
    print(f"-> {tpath3}")
    print(f"-> {out / 'mcs_joint.csv'}, {out / 'mcs_full.csv'}\n-> {tpath}\n-> {tpath2}")


if __name__ == "__main__":
    main()
