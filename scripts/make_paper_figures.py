#!/usr/bin/env python3
"""Data figures of the paper, from figure_data.json
(scripts/make_paper_tables.py). Nothing is typed by hand.

    python scripts/make_paper_figures.py --dir paper/snde-submission

Style of the journal: sans-serif text (Liberation Sans, metric-compatible
with Arial), no text below 7 pt at the printed width of 6.27 in, uppercase
panel letters, legends inside the figure, no frame around the figure,
Okabe-Ito colors with a distinct marker per series so that identity
survives greyscale printing.

Series conventions, identical in every figure:
  grey            smoothers (EWMA, diurnal EWMA, the two-smoother benchmark Z)
  blue circle     the factor-subspace filter (NGF) and the fused NGF-FC
  orange square   the Euclidean vech-GRU control
  green diamond   SPD-SRU
  vermilion       combinations that contain the filter and SPD-SRU

Writes, for every figure, fig_<name>.pdf into --dir and
upload/Figure<n>.eps and upload/Figure<n>.png (600 dpi) for the separate
figure upload. Figure 1 of the paper is a TikZ diagram and is not made
here.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

BLUE, VERM, TEAL, ORANGE, GRAY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#7A7A7A"
INK = "#222222"
SANS = ("Liberation Sans" if any("Liberation Sans" in f.name for f in font_manager.fontManager.ttflist)
        else "Arial")
plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif",
    "font.sans-serif": [SANS, "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": SANS + ":italic",
    "mathtext.bf": SANS + ":bold", "mathtext.fallback": "stixsans",
    "axes.linewidth": 0.6, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlepad": 4,
    "lines.linewidth": 1.3, "savefig.dpi": 600,
})
W = 6.27  # text width of the A4 article with 1 in margins
_ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
_ap.add_argument("--dir", default="paper/snde-submission",
                 help="directory of the manuscript (holds figure_data.json)")
OUT = _ap.parse_args().dir
FIGNUM = {"fig_recursion": 1, "fig_season": 2, "fig_single": 3, "fig_weight": 4,
          "fig_combo": 5, "fig_filter": 6, "fig_gmv": 7}
D = json.load(open(os.path.join(OUT, "figure_data.json")))
PANELS = ("A", "B", "C")
PANEL_TITLE = {"A": "Panel A (15 large caps)", "B": "Panel B (15 mid caps)",
               "C": "Panel C (30 names)"}
DAG = r"$^{\dagger}$"
STYLE = {  # model family -> colour, marker
    "smoother": dict(color=GRAY, marker="v"),
    "ngf": dict(color=BLUE, marker="o"),
    "vech": dict(color=ORANGE, marker="s"),
    "sru": dict(color=TEAL, marker="D"),
    "both": dict(color=VERM, marker="P"),
}


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.02)
    up = os.path.join(OUT, "upload")
    os.makedirs(up, exist_ok=True)
    n = FIGNUM[name]
    fig.savefig(os.path.join(up, f"Figure{n}.eps"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(up, f"Figure{n}.png"), bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)


def letter(ax, s, title=""):
    ax.set_title(f"({s})  {title}" if title else f"({s})", fontweight="bold")


# ── Figure 2: the intraday level factor ──────────────────────────────────
def fig_season():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw={"width_ratios": [1, 1.25]})
    x = [1, 2, 3, 4, 5]
    for name, col, mk, ls in (("A", BLUE, "o", "-"), ("B", ORANGE, "s", "--"), ("C", TEAL, "D", ":")):
        a.plot(x, D["phase"][name], color=col, marker=mk, ms=4.5, ls=ls, label=f"Panel {name}")
    a.axhline(1.0, color=GRAY, lw=0.8, ls="-", zorder=1)
    a.set_xticks(x)
    a.set_xlabel("Block position within the session")
    a.set_ylabel("Phase factor $s_b$")
    a.legend(loc="upper center")
    letter(a, "A", "Level factor")
    P = D["position"]["A"]
    series = (("ewma", "EWMA(0.94)", GRAY, "v", "--"), ("dew", "Diurnal EWMA", INK, "^", "-"),
              ("ngf", "NGF", BLUE, "o", "-"), ("vech", "vech-GRU", ORANGE, "s", "-"),
              ("sru", "SPD-SRU", TEAL, "D", "-"))
    for key, lab, col, mk, ls in series:
        b.plot(x, P[key][:5], color=col, marker=mk, ms=4.5, ls=ls, label=lab)
    b.set_xticks(x)
    b.set_xlabel("Block position within the session")
    b.set_ylabel("Mean test QLIKE, $h=1$")
    b.legend(loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.8)
    letter(b, "B", "Panel A, models fitted to the original covariance")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_season")


# ── Figure 3: single forecasters against the diurnal EWMA ────────────────
def fig_single():
    rows = (("ewma", "EWMA(0.94)", "smoother"), ("lwS", "Ledoit–Wolf" + DAG, "smoother"),
            ("petS", "PETRELS" + DAG, "smoother"), ("ngfS", "NGF" + DAG, "ngf"),
            ("vechS", "vech-GRU" + DAG, "vech"), ("sruS", "SPD-SRU" + DAG, "sru"),
            ("fcFS", "NGF-FC (frozen)" + DAG, "ngf"))
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    y = list(range(len(rows)))[::-1]
    for ax, name, let in zip(axes, PANELS, "ABC"):
        for h, off, fill in ((1, 0.16, True), (5, -0.16, False)):
            d = D["single"][name][str(h)]
            for yi, (key, lab, fam) in zip(y, rows):
                st = STYLE[fam]
                v = d["values"][key] - d["diurnal"]
                ax.scatter(v, yi + off, s=24, marker=st["marker"], zorder=3,
                           facecolor=st["color"] if fill else "white",
                           edgecolor=st["color"], lw=1.0)
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([r[1] for r in rows])
        ax.set_xlabel("QLIKE minus diurnal EWMA")
        ax.set_xlim(-0.9, 4.0)
        ax.grid(axis="y", visible=False)
        letter(ax, let, PANEL_TITLE[name])
    handles = [Line2D([], [], marker="o", ls="", color=INK, markerfacecolor=INK, ms=4.5, label="$h=1$"),
               Line2D([], [], marker="o", ls="", color=INK, markerfacecolor="white", ms=4.5, label="$h=5$")]
    axes[2].legend(handles=handles, loc="lower right")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_single")


# ── Figure 4: loss against the combination weight ────────────────────────
def fig_weight():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    S = D["sweep"]["A"]
    parts = (("ngfS", "NGF" + DAG, "ngf", "-"), ("vechS", "vech-GRU" + DAG, "vech", "--"),
             ("sruS", "SPD-SRU" + DAG, "sru", "-."))
    for ax, anchor, let in zip(axes, ("EWMA", "diurnal EWMA"), "AB"):
        for key, lab, fam, ls in parts:
            st = STYLE[fam]
            c = S[f"{key}|{anchor}"]
            ax.plot(c["beta"], c["test"], color=st["color"], ls=ls, label=lab)
            i = min(range(len(c["beta"])), key=lambda j: abs(c["beta"][j] - c["selected"]))
            ax.scatter([c["beta"][i]], [c["test"][i]], s=30, marker=st["marker"],
                       color=st["color"], zorder=4, edgecolor="white", lw=0.6)
        ax.axhline(S["z"], color=GRAY, lw=1.0, ls=":", zorder=1)
        ax.text(0.99, S["z"] + 0.02, "two smoothers (Z)", color=INK, fontsize=7,
                va="bottom", ha="right")
        ax.set_xlabel(f"Weight on the smoother ({'EWMA' if anchor == 'EWMA' else 'diurnal EWMA'})")
        ax.set_ylim(10.0, 11.7)
        letter(ax, let, f"Smoother: {'EWMA(0.94)' if anchor == 'EWMA' else 'diurnal EWMA'}")
    axes[0].set_ylabel("Test QLIKE, Panel A, $h=1$")
    axes[1].legend(loc="upper center")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_weight")


# ── Figure 5: forecasters and combinations against the two smoothers ─────
def fig_combo():
    rows = (("fcFS", "NGF-FC (frozen)" + DAG, "ngf"), ("sruS", "SPD-SRU" + DAG, "sru"),
            ("ngfS+sm", "NGF" + DAG + " + smoother", "ngf"),
            ("vechS+sm", "vech-GRU" + DAG + " + smoother", "vech"),
            ("sruS+sm", "SPD-SRU" + DAG + " + smoother", "sru"),
            ("ngfS+vechS+sm", "NGF" + DAG + " + vech-GRU" + DAG + " + smoother", "vech"),
            ("ngfS+sruS+sm", "NGF" + DAG + " + SPD-SRU" + DAG + " + smoother", "both"))
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.7), sharey=True)
    y = list(range(len(rows)))[::-1]
    for ax, name, let in zip(axes, PANELS, "ABC"):
        for h, off, fill in ((1, 0.16, True), (5, -0.16, False)):
            d = D["combo"][name][str(h)]
            for yi, (key, lab, fam) in zip(y, rows):
                st = STYLE[fam]
                ax.scatter(d["values"][key] - d["z"], yi + off, s=24, marker=st["marker"],
                           zorder=3, facecolor=st["color"] if fill else "white",
                           edgecolor=st["color"], lw=1.0)
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([r[1] for r in rows])
        ax.set_xlabel("QLIKE minus Z")
        ax.set_xlim(-0.55, 0.75)
        ax.grid(axis="y", visible=False)
        letter(ax, let, f"Panel {name}")
    handles = [Line2D([], [], marker="o", ls="", color=INK, markerfacecolor=INK, ms=4.5, label="$h=1$"),
               Line2D([], [], marker="o", ls="", color=INK, markerfacecolor="white", ms=4.5, label="$h=5$")]
    axes[0].legend(handles=handles, loc="lower right")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_combo")


# ── Figure 6: what the filter adds, and the filter against the control ───
def fig_filter():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1.45, 1]})
    xs, labels = [], []
    width = 0.36
    cols = {"EWMA": GRAY, "diurnal EWMA": INK}
    for i, name in enumerate(PANELS):
        for j, h in enumerate((1, 5)):
            x0 = i * 2.6 + j * 1.1
            f = D["filter"][name][str(h)]["by_smoother"]
            for k, anchor in enumerate(("EWMA", "diurnal EWMA")):
                r = f[anchor]
                x = x0 + (k - 0.5) * width
                if r["w_filter"] < 1e-9:   # the filter is not selected: nothing to show
                    a.text(x, 0.004, "0", ha="center", va="bottom", fontsize=7, color=cols[anchor])
                    continue
                gain = 100.0 * (r["without"] - r["with"]) / r["without"]
                a.bar(x, gain, width=width * 0.92, color=cols[anchor], edgecolor="white",
                      lw=0.6, zorder=3)
                if r["p"] < 0.05 and gain > 0:
                    a.text(x, gain + 0.006, "*", ha="center", va="bottom", fontsize=8, color=INK)
            xs.append(x0)
            labels.append(f"{name}\n$h={h}$")
    a.axhline(0, color=INK, lw=0.8)
    a.set_xticks(xs)
    a.set_xticklabels(labels)
    a.set_ylim(-0.08, 0.74)
    a.set_ylabel("QLIKE reduction (%)")
    a.grid(axis="x", visible=False)
    a.legend(handles=[Line2D([], [], marker="s", ls="", color=cols["EWMA"], ms=5,
                             label="smoother: EWMA(0.94)"),
                      Line2D([], [], marker="s", ls="", color=cols["diurnal EWMA"], ms=5,
                             label="smoother: diurnal EWMA")], loc="upper center", ncol=2,
             columnspacing=1.2, handletextpad=0.3)
    letter(a, "A", "Filter added to SPD-SRU" + DAG + " + smoother")
    for key, fam, lab in (("ratio_ngf", "ngf", "NGF" + DAG), ("ratio_vech", "vech", "vech-GRU" + DAG),
                          ("ratio_sru", "sru", "SPD-SRU" + DAG)):
        vals = [D["filter"][n]["1"][key] for n in PANELS]
        st = STYLE[fam]
        b.plot([0, 1, 2], vals, color=st["color"], marker=st["marker"], ms=5, label=lab)
    b.axhline(1, color=INK, lw=0.8)
    b.set_xticks([0, 1, 2])
    b.set_xticklabels(["A\n$N=15$", "B\n$N=15$", "C\n$N=30$"])
    b.set_xlim(-0.35, 2.35)
    b.set_ylim(0.88, 1.075)
    b.set_ylabel("QLIKE relative to EWMA(0.94), $h=1$")
    b.legend(loc="upper left", ncol=1)
    letter(b, "B", "Single forecasters and dimension")
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_filter")


# ── Figure 7: portfolio variance against turnover ────────────────────────
def fig_gmv():
    pick = (("EWMA(0.94)", "EWMA(0.94)", "smoother", False),
            ("Two smoothers (Z)", "Two smoothers (Z)", "smoother", True),
            ("NGF-FC (frozen)$^{\\dagger}$", "NGF-FC (frozen)" + DAG, "ngf", True),
            ("vech-GRU$^{\\dagger}$ + smoother", "vech-GRU" + DAG + " + smoother", "vech", True),
            ("SPD-SRU$^{\\dagger}$", "SPD-SRU" + DAG, "sru", True),
            ("NGF$^{\\dagger}$ + SPD-SRU$^{\\dagger}$ + smoother",
             "NGF" + DAG + " + SPD-SRU" + DAG + " + smoother", "both", True))
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75))
    handles = []
    for ax, name, let in zip(axes, PANELS, "ABC"):
        g = D["gmv"][name]
        base = g["EWMA(0.94)"]["var"]
        for key, lab, fam, filled in pick:
            st = STYLE[fam]
            x, yv = g[key]["turnover"], 100 * (g[key]["var"] / base - 1)
            ax.scatter(x, yv, s=30, marker=st["marker"], zorder=3,
                       facecolor=st["color"] if filled else "white",
                       edgecolor=st["color"], lw=1.0)
            if name == "A":
                handles.append(Line2D([], [], marker=st["marker"], ls="", ms=5,
                                      color=st["color"],
                                      markerfacecolor=st["color"] if filled else "white",
                                      label=lab))
        ax.axhline(0, color=INK, lw=0.8, zorder=1)
        ax.set_xlabel("Mean turnover per block")
        ax.set_xlim(0.05, 0.42)
        letter(ax, let, f"Panel {name}")
    axes[0].set_ylabel("Realized variance against EWMA (%)")
    fig.tight_layout(w_pad=0.9, rect=(0, 0.13, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, columnspacing=1.6,
               handletextpad=0.4)
    save(fig, "fig_gmv")


if __name__ == "__main__":
    for f in (fig_season, fig_single, fig_weight, fig_combo, fig_filter, fig_gmv):
        f()
    print("figures ->", OUT)
