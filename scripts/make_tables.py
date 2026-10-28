#!/usr/bin/env python3
"""Compile every numerical result table of the manuscript and supplement
from the results store into paper/*.tex + paper/*.csv.

Each .tex file contains ONLY the tabular body (booktabs), with all math
properly escaped, and is \\input verbatim by the manuscript — the tex
carries captions and labels, this script carries every number. If an
input is missing the table is skipped (never silently wrong).

Emitted (manuscript):
    table_main.tex        Table: test QLIKE + DM stats vs NGF (tab:main)
    table_mcs.tex         Table: per-model MCS p-values (tab:mcs)
    table_floor.tex       Table: representation floor (tab:floor)
    table_ablations.tex   Table: ablations, both horizons, seed mean+-sd
    table_gmv.tex         Table: GMV realized variance + turnover
    table_readouts.tex    Table: coherence AUC, four subspaces
    table_sp1var.tex      Table: sub-period-1 differential mean vs
                          block-bootstrap SE (GROUSE/PETRELS vs EWMA)
    table_complexity.tex  Table: measured per-block cost + N-scaling
Emitted (supplement):
    table_sseeds.tex      per-seed test QLIKE, all configurations
    table_sdm.tex         full DM statistics vs NGF
    table_svi_cusum.tex   structural-break detection (S-VI)

Usage: python scripts/make_tables.py [--tag main]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

RESULTS = Path("results")
PAPER = Path("paper")

MODEL_ORDER = ["EWMA", "DCC-GARCH", "DCC-NL", "HAR-DRD", "Ledoit-Wolf",
               "Geodesic RW/drift", "GROUSE", "PETRELS", "SPD-SRU",
               "Euclidean vech-GRU", "NGF"]

TEX_NAME = {
    "EWMA": "EWMA",
    "DCC-GARCH": "DCC-GARCH",
    "DCC-NL": "DCC-NL",
    "HAR-DRD": "HAR-DRD",
    "Ledoit-Wolf": "Ledoit--Wolf",
    "Geodesic RW/drift": "Geodesic RW/drift",
    "GROUSE": r"GROUSE (+EWMA $\lambda, d$)",
    "PETRELS": r"PETRELS (+EWMA $\lambda, d$)",
    "SPD-SRU": "SPD-SRU",
    "Euclidean vech-GRU": "Euclidean vech-GRU",
    "NGF": r"\textbf{NGF (ours)}",
}


def _stars(p):
    if not np.isfinite(p):
        return ""
    return ("^{***}" if p < 0.01 else "^{**}" if p < 0.05
            else "^{*}" if p < 0.10 else "")


def _write(name, header, rows, csv_df=None):
    """Write a booktabs tabular body to paper/{name}.tex (and a csv)."""
    ncol = len(header)
    lines = [r"\begin{tabular}{l" + "c" * (ncol - 1) + "}",
             r"\toprule",
             " & ".join(header) + r" \\",
             r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(PAPER / f"{name}.tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    if csv_df is not None:
        csv_df.to_csv(PAPER / f"{name}.csv", index=False)
    print(f"{name}: {len(rows)} rows")


def _seed_stats(npy_path):
    """(mean, sd) of per-seed mean test QLIKE; sd matches the published
    convention (population sd over the 5 seeds, ddof=0)."""
    arr = np.load(npy_path)
    sm = np.nanmean(arr, axis=1)
    return float(sm.mean()), float(sm.std(ddof=0)), sm


# ═══════════════════════════════════════════════════════════════════════════

def table_main(tag):
    f = RESULTS / tag / "dm_tests.csv"
    if not f.exists():
        return
    dm = pd.read_csv(f)
    sd = {}
    for h in (1, 5):
        p = RESULTS / tag / f"ngf_qlike_h{h}_per_seed.npy"
        sd[h] = _seed_stats(p)[1] if p.exists() else None
    rows, csv_rows = [], []
    for m in MODEL_ORDER:
        cells = [TEX_NAME[m]]
        crow = {"model": m}
        for h in (1, 5):
            if m == "NGF":
                sub = dm[dm["horizon"] == h]
                if not len(sub):
                    cells.append("---"); continue
                q = float(sub["mean_qlike_ngf"].iloc[0])
                s = f" \\pm {sd[h]:.2f}" if sd[h] is not None else ""
                cells.append(rf"$\mathbf{{{q:.3f}{s}}}$")
                crow[f"h{h}"] = q
            else:
                sub = dm[(dm["model"] == m) & (dm["horizon"] == h)]
                if not len(sub):
                    cells.append("---"); crow[f"h{h}"] = np.nan; continue
                q = float(sub["mean_qlike_model"].iloc[0])
                st = float(sub["dm_stat"].iloc[0])
                pv = float(sub["dm_p"].iloc[0])
                cells.append(rf"{q:.3f} $({st:+.1f}){_stars(pv)}$")
                crow[f"h{h}"] = q
                crow[f"dm_h{h}"] = st
                crow[f"p_h{h}"] = pv
        rows.append(cells)
        csv_rows.append(crow)
    _write("table_main", ["Model", "$h = 1$ block", "$h = 1$ day"],
           rows, pd.DataFrame(csv_rows))


def table_mcs(tag):
    f = RESULTS / tag / "mcs_subperiods.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    sps = sorted(df["subperiod"].unique())
    rows, csv_rows = [], []
    for m in [m for m in MODEL_ORDER if m in df["model"].values]:
        cells = [TEX_NAME[m]]
        crow = {"model": m}
        for sp in sps:
            sub = df[(df["model"] == m) & (df["subperiod"] == sp)]
            p = float(sub["mcs_p"].iloc[0])
            surv = bool(sub["in_mcs"].iloc[0])
            cells.append(rf"\textbf{{{p:.3f}}}" if surv else f"{p:.3f}")
            crow[f"sp{sp}"] = p
        rows.append(cells)
        csv_rows.append(crow)
    _write("table_mcs", ["Model"] + [f"Sub-period {sp}" for sp in sps],
           rows, pd.DataFrame(csv_rows))


def table_floor(tag, estimator="subsampled"):
    f = RESULTS / "diagnostics" / "repr_floor.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    df = df[df["estimator"] == estimator]
    orc = df[(df["region"] == "test") & (df["k"] > 0)] \
        .set_index("k")["floor_qlike"]
    if not len(orc):
        return
    ks = sorted(orc.index)
    rows = [[r"Oracle floor $\mathcal{F}_k$"]
            + [f"{orc[k]:.2f}" for k in ks]]
    csv_rows = [{"row": "oracle_floor",
                 **{f"k{k}": orc[k] for k in ks}}]
    for h in (1, 5):
        comp = df[df["region"] == f"EWMA_h{h}_compressed"].set_index("k")
        if not len(comp):
            continue
        r_pi = [rf"$\Pi_k(\mathrm{{EWMA}})$, $h={h}$"]
        r_dm = [rf"DM, NGF vs $\Pi_k(\mathrm{{EWMA}})$, $h={h}$"]
        for k in ks:
            r_pi.append(f"{comp.loc[k, 'floor_qlike']:.2f}"
                        if k in comp.index else "---")
            st = comp.loc[k].get("dm_vs_ngf_stat", np.nan) \
                if k in comp.index else np.nan
            pv = comp.loc[k].get("dm_vs_ngf_p", np.nan) \
                if k in comp.index else np.nan
            r_dm.append(rf"${st:+.2f}{_stars(pv)}$"
                        if np.isfinite(st) else "---")
        rows += [r_pi, r_dm]
        csv_rows.append({"row": f"pi_k_ewma_h{h}",
                         **{f"k{k}": comp.loc[k, "floor_qlike"]
                            for k in ks if k in comp.index}})
        csv_rows.append({"row": f"dm_ngf_vs_pik_h{h}",
                         **{f"k{k}": comp.loc[k].get("dm_vs_ngf_stat",
                                                     np.nan)
                            for k in ks if k in comp.index}})
    _write("table_floor", ["$k$"] + [str(k) for k in ks],
           rows, pd.DataFrame(csv_rows))


def table_h5(tag):
    """Daily-horizon boundary table (Sec. VI-E): h=5 means and DM vs
    EWMA for the models carrying the h=5 story, including the
    compressed-EWMA reference. Positive DM favors EWMA."""
    base = RESULTS / tag
    try:
        e5 = pd.read_csv(base / "qlike_EWMA_h5.csv")["qlike"].values
    except FileNotFoundError:
        return
    from ngf.evaluation import dm_test
    rows, csv_rows = [], []
    spec = [("Ledoit-Wolf", "Ledoit--Wolf"), ("PETRELS", "PETRELS"),
            ("SPD-SRU", "SPD-SRU"), ("NGF", r"\textbf{NGF (ours)}")]
    # compressed-EWMA reference from the floor store
    fl = RESULTS / "diagnostics" / "repr_floor.csv"
    rows.append(["EWMA", f"{np.nanmean(e5):.3f}", "---"])
    csv_rows.append({"model": "EWMA", "h5_mean": np.nanmean(e5)})
    if fl.exists():
        d = pd.read_csv(fl)
        d = d[(d.estimator == "subsampled")
              & (d.region == "EWMA_h5_compressed") & (d.k == 3)]
        if len(d):
            rows.append([r"$\Pi_3(\mathrm{EWMA})$ (compressed ref.)",
                         f"{float(d['floor_qlike'].iloc[0]):.3f}", "---"])
            csv_rows.append({"model": "Pi3_EWMA",
                             "h5_mean": float(d["floor_qlike"].iloc[0])})
    for m, label in spec:
        f = base / f"qlike_{m}_h5.csv"
        if not f.exists():
            continue
        q = pd.read_csv(f)["qlike"].values
        st, pv, _ = dm_test(q, e5, h=5)      # negative favors row model
        rows.append([label, f"{np.nanmean(q):.3f}",
                     rf"${st:+.2f}{_stars(pv)}$"])
        csv_rows.append({"model": m, "h5_mean": np.nanmean(q),
                         "dm_vs_ewma": st, "p": pv})
    _write("table_h5", ["Model", "$h=5$ QLIKE", "DM vs EWMA"],
           rows, pd.DataFrame(csv_rows))


def table_readout_ci(tag):
    """Coherence-AUC inference, both panels (Sec. VI-H): AUCs plus the
    paired block-bootstrap differential of NGF against each alternative
    (from scripts/readout_inference.py)."""
    f = RESULTS / tag / "readout_inference.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    rows, csv_rows = [], []
    for panel in ("test", "val+test"):
        sub = df[df.panel == panel]
        if not len(sub):
            continue
        n_ep = int(sub["n_episodes"].iloc[0])
        rows.append([r"\multicolumn{4}{l}{\emph{" + panel
                     + f" panel ({n_ep} episodes)" + "}}"])
        aucs = sub[sub.comparison.str.startswith("AUC ") &
                   ~sub.comparison.str.contains("-")]
        get_auc = {r_["comparison"].replace("AUC ", ""): r_["value"]
                   for _, r_ in aucs.iterrows()}
        for name in ("NGF filtered", "Raw rolling PCA", "GROUSE",
                     "PETRELS"):
            if name not in get_auc:
                continue
            if name == "NGF filtered":
                rows.append([name, f"{get_auc[name]:.3f}", "---", "---"])
                csv_rows.append({"panel": panel, "subspace": name,
                                 "auc": get_auc[name]})
                continue
            d = sub[sub.comparison == f"AUC(NGF) - AUC({name})"]
            if not len(d):
                continue
            ci = (f"$[{d['ci_lo'].iloc[0]:+.3f}, "
                  f"{d['ci_hi'].iloc[0]:+.3f}]$")
            rows.append([name, f"{get_auc[name]:.3f}", ci,
                         f"{d['p_one_sided'].iloc[0]:.3f}"])
            csv_rows.append({"panel": panel, "subspace": name,
                             "auc": get_auc[name],
                             "diff": d["value"].iloc[0],
                             "ci_lo": d["ci_lo"].iloc[0],
                             "ci_hi": d["ci_hi"].iloc[0],
                             "p_one_sided": d["p_one_sided"].iloc[0]})
    # multicolumn rows are single-cell
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Subspace & AUC ($-a_t$) & $\Delta$ vs NGF (95\% CI) & "
             r"$p$ (1-sided) \\", r"\midrule"]
    for r_ in rows:
        lines.append((r_[0] if len(r_) == 1 else " & ".join(r_)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(PAPER / "table_readout_ci.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    pd.DataFrame(csv_rows).to_csv(PAPER / "table_readout_ci.csv",
                                  index=False)
    print(f"table_readout_ci: {len(rows)} rows")


def table_smcs_sens(tag):
    """Supplement: MCS block-length sensitivity (from
    scripts/sensitivity.py). Survivor set and nearest-miss elimination
    p per block length."""
    f = RESULTS / tag / "sensitivity_mcs.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    rows, csv_rows = [], []
    for bl, g in df.groupby("block_len"):
        surv = sorted(g[g.in_mcs]["model"].unique())
        elim = g[~g.in_mcs]
        near = elim.loc[elim["mcs_p"].idxmax()]
        rows.append([str(bl), ", ".join(surv) + " (all sub-periods)",
                     f"{near['model']} ({near['mcs_p']:.3f}, "
                     f"sp{int(near['subperiod'])})"])
        csv_rows.append({"block_len": bl, "survivors": ";".join(surv),
                         "nearest_miss_model": near["model"],
                         "nearest_miss_p": near["mcs_p"],
                         "nearest_miss_sp": int(near["subperiod"])})
    _write("table_smcs_sens",
           ["Block length", "Surviving set", "Nearest miss ($p$)"],
           rows, pd.DataFrame(csv_rows))


def table_sdmrange(tag):
    """Supplement: per-seed DM ranges for the statistical ties (from
    scripts/sensitivity.py)."""
    f = RESULTS / tag / "sensitivity_dm.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    rows, csv_rows = [], []
    for _, r_ in df.iterrows():
        rows.append([TEX_NAME.get(r_["model"], r_["model"]),
                     f"$h={int(r_['horizon'])}$",
                     f"${r_['dm_seed_mean_series']:+.2f}$",
                     f"$[{r_['dm_min']:+.2f}, {r_['dm_max']:+.2f}]$"])
        csv_rows.append(dict(r_))
    _write("table_sdmrange",
           ["Model", "Horizon", "DM (seed mean)", "Per-seed range"],
           rows, pd.DataFrame(csv_rows))


def table_ablations(tag):
    entries = [(r"NGF (LE, $k=3$, learned gain)", RESULTS / tag),
               ("$k = 2$", RESULTS / "ablation_k2"),
               ("$k = 4$", RESULTS / "ablation_k4"),
               ("$k = 5$", RESULTS / "ablation_k5"),
               ("$k = 6$", RESULTS / "ablation_k6"),
               (r"Fixed gain $\alpha = 0.3$", RESULTS / "ablation_fixed_gain"),
               ("Kernel target", RESULTS / "ablation_kernel_target")]
    rows, csv_rows = [], []
    for label, d in entries:
        cells = [label]
        crow = {"configuration": label}
        ok = True
        for h in (1, 5):
            p = d / f"ngf_qlike_h{h}_per_seed.npy"
            if not p.exists():
                ok = False
                break
            m, s, _ = _seed_stats(p)
            cells.append(rf"${m:.3f} \pm {s:.2f}$")
            crow[f"h{h}_mean"] = m
            crow[f"h{h}_sd"] = s
        if not ok:
            continue
        rows.append(cells)
        csv_rows.append(crow)
    if rows:
        _write("table_ablations",
               ["Configuration", "$h = 1$ block", "$h = 1$ day"],
               rows, pd.DataFrame(csv_rows))


def table_gmv(tag):
    f = RESULTS / tag / "gmv.csv"
    if not f.exists():
        return
    df = pd.read_csv(f).set_index("model")
    rows, csv_rows = [], []
    for m in [m for m in MODEL_ORDER if m in df.index]:
        v = float(df.loc[m, "realized_var_ann"])
        t = float(df.loc[m, "mean_turnover"])
        label = TEX_NAME[m] if m != "NGF" else "NGF"
        rows.append([label, f"{v:.5f}", f"{t:.3f}"])
        csv_rows.append({"model": m, "realized_var_ann": v, "turnover": t})
    _write("table_gmv", ["Model", "Realized variance", "Turnover"],
           rows, pd.DataFrame(csv_rows))


def table_readouts(tag):
    f = RESULTS / tag / "readouts.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    auc = df[df["statistic"].str.contains("AUC", na=False)]

    def _get(pat):
        sub = auc[auc["statistic"].str.contains(pat, regex=False)]
        return float(sub["auc"].iloc[0]) if len(sub) else None

    spec = [("NGF filtered", "AUC (as defined)", "(inverted residual)"),
            ("Raw rolling PCA", "(raw PCA, as defined)", "(raw PCA, inverted)"),
            ("GROUSE tracked", "(GROUSE, as defined)", "(GROUSE, inverted)"),
            ("PETRELS tracked", "(PETRELS, as defined)", "(PETRELS, inverted)")]
    rows, csv_rows = [], []
    for label, p_def, p_inv in spec:
        a, b = _get(p_def), _get(p_inv)
        if a is None or b is None:
            continue
        binv = (rf"\textbf{{{b:.3f}}}" if label == "NGF filtered"
                else f"{b:.3f}")
        rows.append([label, f"{a:.3f}", binv])
        csv_rows.append({"subspace": label, "as_defined": a, "inverted": b})
    if rows:
        _write("table_readouts",
               ["Subspace", "As defined ($a_t$)", "Inverted ($-a_t$)"],
               rows, pd.DataFrame(csv_rows))


def table_sp1var(tag, block_len=25):
    """Sub-period-1 loss differentials vs EWMA (h=1): mean, block SE, t.
    The variance-not-mean explanation of the GROUSE/PETRELS MCS
    inversion (Sec. VI-E)."""
    base = RESULTS / tag
    try:
        e = pd.read_csv(base / "qlike_EWMA_h1.csv")["qlike"].values
        g = pd.read_csv(base / "qlike_GROUSE_h1.csv")["qlike"].values
        p = pd.read_csv(base / "qlike_PETRELS_h1.csv")["qlike"].values
    except FileNotFoundError:
        return
    n = len(e)
    edges = np.linspace(0, n, 4).astype(int)
    sl = slice(edges[0], edges[1])
    rows, csv_rows = [], []
    for name, x in [("GROUSE", g), ("PETRELS", p)]:
        d = (x[sl] - e[sl])
        d = d[np.isfinite(d)]
        nb = len(d) // block_len
        bm = np.array([d[i * block_len:(i + 1) * block_len].mean()
                       for i in range(nb)])
        se = bm.std(ddof=1) / np.sqrt(nb)
        rows.append([name, f"${d.mean():+.2f}$", f"{se:.2f}",
                     f"${d.mean() / se:+.1f}$", f"{np.nanmax(d):.0f}"])
        csv_rows.append({"model": name, "mean_diff": d.mean(),
                         "block_se": se, "t": d.mean() / se,
                         "max_block_loss_diff": float(np.nanmax(d))})
    _write("table_sp1var",
           ["Model", "Mean diff.\\ vs EWMA", "Block SE", "$t$",
            "Max.\\ block diff."],
           rows, pd.DataFrame(csv_rows))


def table_complexity(tag):
    f = RESULTS / "diagnostics" / "complexity.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    Ns = sorted(df["N"].unique())
    models = ["NGF filter step", "SPD-SRU step", "GROUSE step",
              "PETRELS step", "Observation eigendecomposition"]
    rows, ok = [], False
    for m in models:
        sub = df[df["model"] == m].set_index("N")["ms_per_block"]
        if not len(sub):
            continue
        ok = True
        rows.append([m] + [f"{sub[N]:.2f}" if N in sub.index else "---"
                           for N in Ns])
    if ok:
        _write("table_complexity",
               ["Per-block cost (ms)"] + [f"$N = {N}$" for N in Ns],
               rows, df)


# ═══════════════════════════════════════════════════════════════════════════
# Supplement tables
# ═══════════════════════════════════════════════════════════════════════════

def table_panelb(tag):
    """Supplement S-VIII headline: Panel B (15 mid-caps) at h=1 —
    replication of the structural findings and the dynamics shortfall
    the diagnostic detects. From results/panelB/{main,k2}/dm_tests.csv,
    diagnostics/{repr_floor,rank_repair}.csv."""
    pb = RESULTS / "panelB"
    fdm = pb / "main" / "dm_tests.csv"
    frr = pb / "diagnostics" / "rank_repair.csv"
    ffl = pb / "diagnostics" / "repr_floor.csv"
    if not (fdm.exists() and frr.exists() and ffl.exists()):
        return
    dm = pd.read_csv(fdm)
    rr = pd.read_csv(frr)
    fl = pd.read_csv(ffl)

    def _mean(model):
        sub = dm[(dm.model == model) & (dm.horizon == 1)]
        return float(sub["mean_qlike_model"].iloc[0]) if len(sub) else None

    rows, csv_rows = [], []
    rows.append(["EWMA (uncompressed)", f"{_mean('EWMA'):.3f}", "---"])
    flr = fl[(fl.estimator == "subsampled") & (fl.region == "test")]
    f2 = float(flr[flr.k == 2]["floor_qlike"].iloc[0])
    f3 = float(flr[flr.k == 3]["floor_qlike"].iloc[0])
    rows.append([r"Oracle floor $\mathcal{F}_2$ / $\mathcal{F}_3$",
                 f"{f2:.2f} / {f3:.2f}", "---"])
    for k in (2, 3):
        r_ = rr[(rr.k == k) & (rr.horizon == 1)].iloc[0]
        rows.append([rf"$\Pi_{k}(\mathrm{{EWMA}})$ (compressed ref.)",
                     f"{r_['pi_k_ewma']:.3f}", "---"])
    for m in ("Ledoit-Wolf", "DCC-GARCH", "GROUSE", "PETRELS"):
        v = _mean(m)
        if v is not None:
            rows.append([TEX_NAME.get(m, m), f"{v:.3f}", "---"])
    for tag_, k, label in [("main", 3, r"NGF, $k=3$ (pre-registered)"),
                           ("k2", 2,
                            r"NGF, $k=2$ (diagnostic-guided refit)")]:
        r_ = rr[(rr.tag == tag_) & (rr.horizon == 1)].iloc[0]
        sd = (rf" \pm {r_['ngf_seed_sd']:.2f}"
              if np.isfinite(r_["ngf_seed_sd"]) else "")
        rows.append([label, rf"${r_['ngf_mean']:.3f}{sd}$",
                     rf"${r_['dm_vs_ref']:+.2f}{_stars(r_['p'])}$"])
    csv_rows = [{"row": r_[0], "h1": r_[1], "dm_vs_ref": r_[2]}
                for r_ in rows]
    _write("table_panelb",
           ["Model / reference", "$h=1$ QLIKE",
            r"DM vs own $\Pi_k$ ref."],
           rows, pd.DataFrame(csv_rows))


def table_panelb_ranks(tag):
    """Supplement S-VIII: the Panel B rank sweep — NGF at each k versus
    its own compressed reference (from scripts/panelb_rank_repair.py)."""
    f = RESULTS / "panelB" / "diagnostics" / "rank_repair.csv"
    if not f.exists():
        return
    rr = pd.read_csv(f).sort_values(["horizon", "k"])
    rows, csv_rows = [], []
    for _, r_ in rr.iterrows():
        rows.append([f"$k={int(r_['k'])}$", f"$h={int(r_['horizon'])}$",
                     f"{r_['ngf_mean']:.3f}", f"{r_['pi_k_ewma']:.3f}",
                     f"{r_['gap_to_ref']:+.3f}",
                     rf"${r_['dm_vs_ref']:+.2f}{_stars(r_['p'])}$"])
        csv_rows.append(dict(r_))
    _write("table_panelb_ranks",
           ["Rank", "Horizon", "NGF", r"$\Pi_k(\mathrm{EWMA})$",
            "Gap", "DM"],
           rows, pd.DataFrame(csv_rows))


def table_sseeds(tag):
    entries = [(r"NGF ($k{=}3$)", RESULTS / tag),
               ("$k = 2$", RESULTS / "ablation_k2"),
               ("$k = 4$", RESULTS / "ablation_k4"),
               ("$k = 5$", RESULTS / "ablation_k5"),
               ("$k = 6$", RESULTS / "ablation_k6"),
               ("Fixed gain", RESULTS / "ablation_fixed_gain"),
               ("Kernel target", RESULTS / "ablation_kernel_target")]
    rows, csv_rows = [], []
    for h, panel in [(1, r"\emph{$h = 1$ block}"),
                     (5, r"\emph{$h = 1$ day}")]:
        rows.append([r"\multicolumn{8}{l}{" + panel + "}"] )
        h_entries = entries + [("SPD-SRU (baseline)",
                                RESULTS / tag, "spdsru")]
        for entry in h_entries:
            label, d = entry[0], entry[1]
            stem = entry[2] if len(entry) > 2 else "ngf"
            p = d / f"{stem}_qlike_h{h}_per_seed.npy"
            if not p.exists():
                continue
            m, s, sm = _seed_stats(p)
            rows.append([label] + [f"{v:.3f}" for v in sm]
                        + [f"{m:.3f}", f"{s:.3f}"])
            csv_rows.append({"configuration": label, "horizon": h,
                             **{f"seed{i}": sm[i] for i in range(len(sm))},
                             "mean": m, "sd": s})
    # multicolumn rows are single-cell; handle manually
    ncol = 8
    lines = [r"\begin{tabular}{l" + "c" * (ncol - 1) + "}", r"\toprule",
             " & ".join(["Configuration", "s0", "s1", "s2", "s3", "s4",
                         "mean", "sd"]) + r" \\", r"\midrule"]
    for r in rows:
        if len(r) == 1:
            lines.append(r[0] + r" \\")
        else:
            lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(PAPER / "table_sseeds.tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    pd.DataFrame(csv_rows).to_csv(PAPER / "table_sseeds.csv", index=False)
    print(f"table_sseeds: {len(rows)} rows")


def _fmt_p(p):
    if p < 1e-15:
        return r"$<10^{-15}$"
    exp = int(np.floor(np.log10(p)))
    mant = p / 10 ** exp
    return rf"${mant:.1f}\times 10^{{{exp}}}$"


def table_sdm(tag):
    f = RESULTS / tag / "dm_tests.csv"
    if not f.exists():
        return
    dm = pd.read_csv(f)
    rows, csv_rows = [], []
    for m in [m for m in MODEL_ORDER if m != "NGF"
              and m in dm["model"].values]:
        cells = [TEX_NAME[m] if m != "NGF" else "NGF"]
        crow = {"model": m}
        for h in (1, 5):
            sub = dm[(dm["model"] == m) & (dm["horizon"] == h)]
            st = float(sub["dm_stat"].iloc[0])
            pv = float(sub["dm_p"].iloc[0])
            cells += [f"${st:+.2f}$", _fmt_p(pv)]
            crow[f"dm_h{h}"], crow[f"p_h{h}"] = st, pv
        rows.append(cells)
        csv_rows.append(crow)
    _write("table_sdm",
           ["Model", "DM ($h{=}1$)", "$p$", "DM ($h{=}5$)", "$p$"],
           rows, pd.DataFrame(csv_rows))


def table_svi_cusum(tag):
    f = RESULTS / tag / "readouts.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    cus = df[df["statistic"].str.contains("CUSUM", na=False)]
    if not len(cus):
        return
    rows, csv_rows = [], []
    for _, r in cus.iterrows():
        n_ev = int(r["n_events"])
        det = f"{int(round(r['detection_rate'] * n_ev))}/{n_ev}"
        delay = (f"{r['mean_delay']:.0f} blocks"
                 if np.isfinite(r["mean_delay"]) else "---")
        rows.append([r["statistic"].replace("NGF velocity", "NGF velocity")
                     .replace("_", r"\_"),
                     det, delay, f"{r['false_alarms_per_1k']:.1f}"])
        csv_rows.append({"statistic": r["statistic"], "det_rate": det,
                         "mean_delay": r["mean_delay"],
                         "fa_per_1k": r["false_alarms_per_1k"]})
    _write("table_svi_cusum",
           ["Statistic", "Det.\\ rate", "Mean delay", "FA / 1k"],
           rows, pd.DataFrame(csv_rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    PAPER.mkdir(exist_ok=True)
    for fn in (table_main, table_mcs, table_floor, table_h5,
               table_ablations, table_gmv, table_readouts,
               table_readout_ci, table_sp1var, table_complexity,
               table_panelb, table_panelb_ranks,
               table_sseeds, table_sdm, table_sdmrange,
               table_svi_cusum, table_smcs_sens):
        fn(args.tag)


if __name__ == "__main__":
    main()
