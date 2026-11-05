#!/usr/bin/env python3
"""Compile the v2 paper tables from the results store.

Emits paper/table_v2_*.tex (and .csv). Where a results directory does
not exist yet, a clearly marked placeholder table is written instead, so
the manuscript always compiles; rerun after experiments land to replace
placeholders with measured numbers. Nothing is ever typed by hand.

Usage:
    python scripts/make_tables.py [--fc-tag fc_main] [--br-tag br_main]
        [--fcbr-tag fcbr_main] [--tax-tag family_tax]
        [--out ../paper-v2 or paper/]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

PLACEHOLDER_NOTE = ("% PLACEHOLDER — generated before the experiment ran.\n"
                    "% Rerun scripts/make_tables.py once results/{tag} "
                    "exists.\n")


def stars(p):
    if not np.isfinite(p):
        return ""
    return "$^{***}$" if p < .01 else "$^{**}$" if p < .05 else \
        "$^{*}$" if p < .10 else ""


def write(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    print(f"  wrote {path}")


def table_main(res_dirs: dict, out: Path):
    """Headline: v2 variants vs EWMA / v1 NGF at both horizons."""
    rows, have_any = [], False
    for name, d in res_dirs.items():
        f = d / "dm_tests.csv"
        if not f.exists():
            continue
        have_any = True
        df = pd.read_csv(f)
        mean_col = [c for c in df.columns
                    if c.startswith("mean_qlike_") and c != "mean_qlike_model"]
        for h in sorted(df["horizon"].unique()):
            sub = df[df.horizon == h]
            ew = sub[sub.model == "EWMA"]
            if len(ew):
                r = ew.iloc[0]
                rows.append({
                    "model": name, "horizon": h,
                    "qlike": r[mean_col[0]] if mean_col else np.nan,
                    "qlike_ewma": r["mean_qlike_model"],
                    "dm_vs_ewma": r["dm_stat"], "p": r["dm_p"]})
    if not have_any:
        body = (PLACEHOLDER_NOTE +
                "\\begin{tabular}{lcccc}\n\\toprule\n"
                "Model & $h$ & QLIKE & EWMA & DM vs EWMA \\\\\n"
                "\\midrule\n"
                "NGF-FC & 1 & --- & --- & --- \\\\\n"
                "NGF-FC & 5 & --- & --- & --- \\\\\n"
                "NGF-BR & 1 & --- & --- & --- \\\\\n"
                "NGF-BR & 5 & --- & --- & --- \\\\\n"
                "NGF-FC+BR & 1 & --- & --- & --- \\\\\n"
                "NGF-FC+BR & 5 & --- & --- & --- \\\\\n"
                "\\bottomrule\n\\end{tabular}\n")
        write(out / "table_v2_main.tex", body)
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "table_v2_main.csv", index=False)
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Model & $h$ & QLIKE & EWMA & DM vs EWMA \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(
            f"{r['model']} & {int(r['horizon'])} & {r['qlike']:.3f} & "
            f"{r['qlike_ewma']:.3f} & "
            f"${r['dm_vs_ewma']:+.2f}${stars(r['p'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "table_v2_main.tex", "\n".join(lines) + "\n")


def table_tax(tax_dir: Path, out: Path):
    f = tax_dir / "family_tax.csv"
    if not f.exists():
        body = (PLACEHOLDER_NOTE +
                "\\begin{tabular}{lcc}\n\\toprule\n"
                "Family & tax ($h{=}1$) & tax ($h{=}5$) \\\\\n\\midrule\n"
                "identity (full cone) & 0 & 0 \\\\\n"
                "$\\Pi_3$ & --- & --- \\\\\n"
                "$\\Pi_3+\\mathrm{band}(b)$, $b=1..N{-}1$ & --- & --- \\\\\n"
                "$\\Pi_3+\\mathrm{sector}$ & --- & --- \\\\\n"
                "\\bottomrule\n\\end{tabular}\n")
        write(out / "table_v2_tax.tex", body)
        return
    df = pd.read_csv(f)
    # main-text table shows a condensed band sweep; the full sweep stays
    # in the csv (supplement)
    keep = ~df["family"].str.contains(r"\+band\(") | df["family"].str.contains(
        r"\+band\((?:1|2|5|10|14)\)$")
    piv = df[keep].pivot_table(index="family", columns="horizon",
                               values="tax", sort=False)
    df.pivot_table(index="family", columns="horizon", values="tax",
                   sort=False).to_csv(out / "table_v2_tax_full.csv")
    piv.to_csv(out / "table_v2_tax.csv")
    lines = ["\\begin{tabular}{lcc}", "\\toprule",
             "Family & tax ($h{=}1$) & tax ($h{=}5$) \\\\", "\\midrule"]
    for fam, r in piv.iterrows():
        c1 = f"{r.get(1, np.nan):+.3f}" if np.isfinite(r.get(1, np.nan)) else "---"
        c5 = f"{r.get(5, np.nan):+.3f}" if np.isfinite(r.get(5, np.nan)) else "---"
        fam_tex = (fam.replace("Pi_", "$\\Pi_{").replace("+band(", "}$+band(")
                   .replace("+sector", "}$+sector")
                   if fam.startswith("Pi_") else fam)
        if fam.startswith("Pi_") and "}" not in fam_tex:
            fam_tex += "}$"
        lines.append(f"{fam_tex} & {c1} & {c5} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "table_v2_tax.tex", "\n".join(lines) + "\n")


def table_mcs(res_dirs: dict, out: Path):
    rows, have = [], False
    for name, d in res_dirs.items():
        f = d / "mcs_subperiods.csv"
        if f.exists():
            have = True
            df = pd.read_csv(f)
            df["run"] = name
            rows.append(df)
    if not have:
        body = (PLACEHOLDER_NOTE +
                "\\begin{tabular}{lccc}\n\\toprule\n"
                "Model & SP1 & SP2 & SP3 \\\\\n\\midrule\n"
                "EWMA & --- & --- & --- \\\\\n"
                "NGF-FC & --- & --- & --- \\\\\n"
                "\\bottomrule\n\\end{tabular}\n")
        write(out / "table_v2_mcs.tex", body)
        return
    df = pd.concat(rows)
    df.to_csv(out / "table_v2_mcs.csv", index=False)
    piv = df.drop_duplicates(["model", "subperiod"]).pivot_table(
        index="model", columns="subperiod", values="mcs_p")
    lines = ["\\begin{tabular}{lccc}", "\\toprule",
             "Model & SP1 & SP2 & SP3 \\\\", "\\midrule"]
    for m, r in piv.iterrows():
        cells = []
        for sp in (1, 2, 3):
            v = r.get(sp, np.nan)
            if not np.isfinite(v):
                cells.append("---")
            else:
                cells.append(f"\\textbf{{{v:.3f}}}" if v >= 0.10
                             else f"{v:.3f}")
        lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "table_v2_mcs.tex", "\n".join(lines) + "\n")


def table_readouts(res_dirs: dict, out: Path):
    rows, have = [], False
    for name, d in res_dirs.items():
        f = d / "readouts.csv"
        if f.exists():
            have = True
            df = pd.read_csv(f)
            df["run"] = name
            rows.append(df)
    if not have:
        body = (PLACEHOLDER_NOTE +
                "\\begin{tabular}{lc}\n\\toprule\n"
                "Subspace & coherence AUC \\\\\n\\midrule\n"
                "NGF-FC (filtered) & --- \\\\\n"
                "raw rolling PCA & --- \\\\\n"
                "v1 NGF (reference) & 0.780 \\\\\n"
                "\\bottomrule\n\\end{tabular}\n")
        write(out / "table_v2_readouts.tex", body)
        return
    df = pd.concat(rows)
    df.to_csv(out / "table_v2_readouts.csv", index=False)
    lines = ["\\begin{tabular}{lc}", "\\toprule",
             "Subspace & coherence AUC \\\\", "\\midrule"]
    raw_done = set()
    for _, r in df.iterrows():
        stat = str(r["statistic"])
        panel = "B" if "Panel B" in str(r["run"]) else "A"
        if "raw PCA" in stat:
            if panel in raw_done:
                continue
            raw_done.add(panel)
            label = f"raw rolling PCA (Panel {panel})"
        else:
            label = str(r["run"])
        lines.append(f"{label} & {r['auc']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "table_v2_readouts.tex", "\n".join(lines) + "\n")



# ═══════════════════════════════════════════════════════════════════════════
# Supplement tables (S-III, S-IV, S-X, S-XI)
# ═══════════════════════════════════════════════════════════════════════════

def table_v2_seeds(res_dirs: dict, out: Path):
    """Per-seed test QLIKE means for every treatment run, both horizons."""
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Run ($h$) & s0 & s1 & s2 & s3 & s4 & sd \\\\", "\\midrule"]
    wrote = False
    for name, d in res_dirs.items():
        for h in (1, 5):
            f = d / f"v2_qlike_h{h}_per_seed.npy"
            if not f.exists():
                continue
            wrote = True
            a = np.load(f)
            m = np.nanmean(a, axis=1)
            cells = " & ".join(f"{v:.3f}" for v in m)
            lines.append(f"{name} ({h}) & {cells} & "
                         f"{m.std(ddof=1):.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if wrote:
        write(out / "table_v2_seeds.tex", "\n".join(lines) + "\n")


def table_v2_dm(fc_dir: Path, out: Path):
    """Full DM statistics of every reference/frozen series vs NGF-FC."""
    f = fc_dir / "dm_tests.csv"
    if not f.exists():
        return
    df = pd.read_csv(f).sort_values(["horizon", "model"])
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             "Model & $h$ & QLIKE & DM vs NGF-FC & $p$ \\\\", "\\midrule"]
    for _, r in df.iterrows():
        p = r["dm_p"]
        pstr = "$<10^{-4}$" if p < 1e-4 else f"{p:.4f}"
        lines.append(f"{r['model']} & {int(r['horizon'])} & "
                     f"{r['mean_qlike_model']:.3f} & "
                     f"${-r['dm_stat']:+.2f}${stars(p)} & {pstr} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "table_v2_dm.tex", "\n".join(lines) + "\n")


def table_v2_taxfull(tax_dir: Path, out: Path):
    """Full bandwidth sweep of the family tax (S-XI)."""
    f = tax_dir / "family_tax.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    piv = df.pivot_table(index="family", columns="horizon",
                         values="tax", sort=False)
    lines = ["\\begin{tabular}{lcc}", "\\toprule",
             "Family & tax ($h{=}1$) & tax ($h{=}5$) \\\\", "\\midrule"]
    for fam, r in piv.iterrows():
        fam_tex = (fam.replace("Pi_", "$\\Pi_{").replace(
            "+band(", "}$+band(").replace("+sector", "}$+sector")
            if fam.startswith("Pi_") else fam)
        if fam.startswith("Pi_") and "}" not in fam_tex:
            fam_tex += "}$"
        lines.append(f"{fam_tex} & {r.get(1, np.nan):+.3f} & "
                     f"{r.get(5, np.nan):+.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "table_v2_taxfull.tex", "\n".join(lines) + "\n")


def table_v2_beta(fc_dir: Path, out: Path):
    """Learned gate/forgetting summary per seed (S-XI)."""
    f = fc_dir / "beta_summary.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    lines = ["\\begin{tabular}{ccccccc}", "\\toprule",
             "Seed & $\\gamma$ & $\\bar\\beta$ & sd($\\beta_t$) & "
             "$\\bar\\beta$ calm & $\\bar\\beta$ stress & "
             "slope on $\\log$RV \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(f"{int(r['seed'])} & {r['gamma']:.4f} & "
                     f"{r['beta_mean']:.4f} & {r['beta_sd']:.4f} & "
                     f"{r['beta_calm']:.4f} & {r['beta_stress']:.4f} & "
                     f"${r['slope_beta_on_logRV']:+.5f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out / "table_v2_beta.tex", "\n".join(lines) + "\n")


def table_v2_gmv(res_dirs: dict, out: Path):
    """GMV realized variance + turnover for the treatment runs (S-X)."""
    lines = ["\\begin{tabular}{lcc}", "\\toprule",
             "Model & GMV var.\\ (ann.) & turnover \\\\", "\\midrule"]
    seen = set()
    wrote = False
    for name, d in res_dirs.items():
        f = d / "gmv.csv"
        if not f.exists():
            continue
        wrote = True
        df = pd.read_csv(f)
        panel = " (Panel B)" if "Panel B" in name else ""
        for _, r in df.iterrows():
            label = (name if r["model"] not in ("EWMA", "Ledoit-Wolf")
                     else r["model"] + panel)
            if label in seen:
                continue
            seen.add(label)
            lines.append(f"{label} & {r['realized_var_ann']:.5f} & "
                         f"{r['mean_turnover']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if wrote:
        write(out / "table_v2_gmv.tex", "\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc-tag", default="fc_main")
    ap.add_argument("--br-tag", default="br_main")
    ap.add_argument("--fcbr-tag", default="fcbr_main")
    ap.add_argument("--frozen-tag", default="fc_frozen")
    ap.add_argument("--panelb-tag", default="panelB/fc_panelB")
    ap.add_argument("--tax-tag", default="family_tax")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    res = Path(args.results)
    out = Path(args.out)
    res_dirs = {"NGF-FC": res / args.fc_tag,
                "NGF-FC (frozen)": res / args.frozen_tag,
                "NGF-BR": res / args.br_tag,
                "NGF-FC+BR": res / args.fcbr_tag,
                "NGF-FC (Panel B)": res / args.panelb_tag}
    table_main(res_dirs, out)
    table_tax(res / args.tax_tag, out)
    table_mcs(res_dirs, out)
    table_readouts(res_dirs, out)
    table_v2_seeds(res_dirs, out)
    table_v2_dm(res / args.fc_tag, out)
    table_v2_taxfull(res / args.tax_tag, out)
    table_v2_beta(res / args.fc_tag, out)
    table_v2_gmv(res_dirs, out)


if __name__ == "__main__":
    main()
