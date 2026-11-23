#!/usr/bin/env python3
"""Tables and in-text numbers of the paper, from the stored results.

Reads, for each panel, results/panelX/combinations/
(scripts/combination_analysis.py, scripts/paper_mcs.py), the run-level
files of the runs of scripts/run_experiments.py and the summaries of the
fused filter. Writes into --out:

    numbers.tex            one \\setval{key}{value} per number quoted in the
                           text; the manuscript prints them with \\val{key},
                           so no number in the text is typed by hand
    table_*.tex            the tabular environments of the main paper
    table_s_*.tex          the tabular environments of the supplement
    figure_data.json       the numbers plotted by figures-source/make_figures.py

    python scripts/make_paper_tables.py --out paper/snde-submission
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PANELS = {
    "A": {"base": "results/panelA", "run": "results/panelA/seasonal",
          "original": "results/panelA/original",
          "fc_original": "results/panelA/fc_original",
          "cap300": {"vech": "results/panelA/cap300_vech",
                     "sru": "results/panelA/cap300_spdsru"},
          "fc": {"fcFS": "results/panelA/fc_frozen_seasonal",
                 "fcS": "results/panelA/fc_seasonal"}},
    "B": {"base": "results/panelB", "run": "results/panelB/seasonal",
          "original": "results/panelB/original",
          "fc_original": "results/panelB/fc_original",
          "cap300": {"vech": "results/panelB/cap300_vech"},
          "fc": {"fcFS": "results/panelB/fc_frozen_seasonal",
                 "fcS": "results/panelB/fc_seasonal"}},
    "C": {"base": "results/panelC", "run": "results/panelC/seasonal",
          "fc": {"fcFS": "results/panelC/fc_frozen_seasonal"}},
}
HZ = (1, 5)
S = {  # short key -> series label in the result files
    "ewma": "EWMA", "dew": "diurnal EWMA", "ewmaS": "EWMA (seasonal)",
    "ngf": "NGF", "vech": "Euclidean vech-GRU", "sru": "SPD-SRU",
    "fc": "NGF-FC", "ngfS": "NGF (seasonal)",
    "vechS": "Euclidean vech-GRU (seasonal)", "sruS": "SPD-SRU (seasonal)",
    "fcS": "NGF-FC (seasonal)", "fcFS": "NGF-FC (frozen, seasonal)",
    "lw": "Ledoit-Wolf", "lwS": "Ledoit-Wolf (seasonal)",
    "dcc": "DCC-GARCH", "dccS": "DCC-GARCH (seasonal)",
    "dccnl": "DCC-NL", "dccnlS": "DCC-NL (seasonal)",
    "har": "HAR-DRD", "harS": "HAR-DRD (seasonal)",
    "pet": "PETRELS", "petS": "PETRELS (seasonal)",
    "grouse": "GROUSE", "grouseS": "GROUSE (seasonal)",
    "rw": "Geodesic RW/drift", "rwS": "Geodesic RW/drift (seasonal)",
}
DISPLAY = {  # short key -> name printed in tables
    "ewma": "EWMA(0.94)", "dew": "Diurnal EWMA", "ewmaS": "Diurnal EWMA(0.94)",
    "ngf": "NGF", "vech": "vech-GRU", "sru": "SPD-SRU", "fc": "NGF-FC (joint)",
    "ngfS": "NGF", "vechS": "vech-GRU", "sruS": "SPD-SRU",
    "fcS": "NGF-FC (joint)", "fcFS": "NGF-FC (frozen)",
    "lw": "Ledoit--Wolf", "lwS": "Ledoit--Wolf", "dcc": "DCC-GARCH",
    "dccS": "DCC-GARCH", "dccnl": "DCC-NL", "dccnlS": "DCC-NL",
    "har": "Cholesky-HAR", "harS": "Cholesky-HAR", "pet": "PETRELS",
    "petS": "PETRELS", "grouse": "GROUSE", "grouseS": "GROUSE",
    "rw": "Geodesic random walk", "rwS": "Geodesic random walk",
}
Z_CANDIDATES = [("EWMA(second rate)", "diurnal EWMA"),
                ("diurnal EWMA(second rate)", "EWMA"),
                ("diurnal EWMA(second rate)", "diurnal EWMA")]
Z_NAMES = {("EWMA(second rate)", "diurnal EWMA"): r"EWMA($\lambda_2$) + diurnal EWMA",
           ("diurnal EWMA(second rate)", "EWMA"): r"diurnal EWMA($\lambda_2$) + EWMA",
           ("diurnal EWMA(second rate)", "diurnal EWMA"): r"diurnal EWMA($\lambda_2$) + diurnal EWMA"}
ANCH = {"EWMA": "E", "diurnal EWMA": "D"}
ANCH_NAME = {"EWMA": "EWMA", "diurnal EWMA": "diurnal EWMA"}
HAC_LAGS = (8, 25, 50)


# ── formatting ───────────────────────────────────────────────────────────

def f3(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.3f}"


def f2(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def fdm(x):
    """Diebold-Mariano statistic for math mode."""
    return "--" if x is None or not np.isfinite(x) else f"{x:+.2f}".replace("+", "")


def fp(p):
    if p is None or not np.isfinite(p):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fint(x):
    return f"{int(x):,}".replace(",", "{,}")


def dm_lag(a, b, h, lag):
    """Diebold-Mariano statistic with Harvey-Leybourne-Newbold correction
    and the Newey-West truncation lag set by hand (as in
    scripts/combination_analysis.py)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[np.isfinite(d)]
    n = len(d)
    dbar = d.mean()
    var = np.mean((d - dbar) ** 2)
    for l in range(1, lag + 1):
        var += 2 * (1 - l / (lag + 1)) * np.mean((d[l:] - dbar) * (d[:-l] - dbar))
    stat = dbar / np.sqrt(max(var, 1e-300) / n)
    return float(stat * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))


# ── data access ──────────────────────────────────────────────────────────

class Panel:
    def __init__(self, root: Path, name: str):
        self.name, self.spec = name, PANELS[name]
        self.root = root
        c = root / self.spec["base"] / "combinations"
        self.series = pd.read_csv(c / "series.csv")
        self.two = pd.read_csv(c / "two_way.csv")
        self.tri = pd.read_csv(c / "three_way.csv")
        self.pairs = pd.read_csv(c / "dm_pairs.csv")
        self.mcs = pd.read_csv(c / "mcs_paper.csv")
        self.sweep = pd.read_csv(c / "two_way_sweep.csv")
        self.anchors = json.load(open(c / "anchors.json"))
        self.csum = json.load(open(c / "summary.json"))
        self.loss = {h: pd.read_csv(c / f"losses_h{h}.csv") for h in HZ}
        self.summary = json.load(open(root / self.spec["run"] / "summary.json"))
        self.info = pd.read_csv(root / self.spec["base"] / "panel_summary.csv").iloc[0]
        self.cond = pd.read_csv(root / self.spec["base"] / "conditioning.csv")
        self.labels = set(self.series.series)
        self._q = {(r.series, r.horizon): r for r in self.series.itertuples()}
        self._dm = {}
        for r in self.pairs.itertuples():
            self._dm[(r.horizon, r.a, r.b)] = (r.dm, r.p)
            self._dm[(r.horizon, r.b, r.a)] = (-r.dm, r.p)

    def has(self, label):
        return label in self.labels

    def row(self, label, h):
        return self._q[(label, h)]

    def q(self, label, h):
        return float(self._q[(label, h)].qlike) if (label, h) in self._q else np.nan

    def dm(self, a, b, h):
        if a == b:
            return (0.0, 1.0)
        return self._dm.get((h, a, b), (np.nan, np.nan))

    def zero_parameter(self, h):
        """The two-smoother combinations and the one with the lowest
        validation QLIKE (the benchmark Z)."""
        rows = []
        for partner, anchor in Z_CANDIDATES:
            r = self.two[(self.two.horizon == h) & (self.two.partner == partner)
                         & (self.two.anchor == anchor)].iloc[0]
            rows.append(r)
        best = min(rows, key=lambda r: r.val_qlike)
        return rows, best, f"{best.partner} + {best.anchor}"

    def two_way(self, partner, h, anchor=None):
        """Row of a partner's combination; anchor=None picks the anchor
        with the lower validation QLIKE."""
        t = self.two[(self.two.horizon == h) & (self.two.partner == partner)]
        if anchor is not None:
            t = t[t.anchor == anchor]
        r = t.sort_values("val_qlike").iloc[0]
        return r, f"{r.partner} + {r.anchor}"

    def three_way(self, a, b, h, anchor=None):
        t = self.tri[(self.tri.horizon == h) & (self.tri.model_a == a)
                     & (self.tri.model_b == b)]
        if anchor is not None:
            t = t[t.anchor == anchor]
        r = t.sort_values("val_qlike").iloc[0]
        return r, f"{a} + {b} + {r.anchor}"

    def mcs_p(self, label, h, design="with combinations", window="full"):
        m = self.mcs[(self.mcs.design == design) & (self.mcs.horizon == h)
                     & (self.mcs.window == window) & (self.mcs.series == label)]
        return float(m.mcs_p.iloc[0]) if len(m) else np.nan

    def mcs_set(self, h, design="with combinations", window="full"):
        m = self.mcs[(self.mcs.design == design) & (self.mcs.horizon == h)
                     & (self.mcs.window == window)]
        return m[m.in_mcs].sort_values("qlike").series.tolist(), len(m)

    def per_seed(self, stem, h):
        p = self.root / self.spec["run"] / f"{stem}_qlike_h{h}_per_seed.npy"
        return np.nanmean(np.load(p), axis=1) if p.exists() else None

    def epochs(self, stem, run="run"):
        if run not in self.spec:
            return None
        p = self.root / self.spec[run] / f"{stem}_training.csv"
        if not p.exists():
            return None
        t = pd.read_csv(p)
        return (t.groupby("seed")["epoch"].max() + 1).tolist()

    def cap300(self, key, h):
        """Test QLIKE of an estimated benchmark fitted to the original
        covariance under the limit of 300 epochs."""
        d = self.spec.get("cap300", {}).get(key)
        if d is None:
            return None
        s = json.load(open(self.root / d / "summary.json"))
        return s["mean_test_qlike"][f"{S[key]} h={h}"]

    def fc_summary(self, key):
        d = self.spec["fc"].get(key)
        if d is None or not (self.root / d / "summary.json").exists():
            return None
        s = json.load(open(self.root / d / "summary.json"))
        t = pd.read_csv(self.root / d / "fc_training.csv")
        s["epochs"] = (t.groupby("seed")["epoch"].max() + 1).tolist()
        return s

    def by_position(self, label, h):
        L = self.loss[h]
        pos = L["t"].to_numpy() % 5
        v = L[label].to_numpy()
        return [float(np.nanmean(v[pos == b])) for b in range(5)] + [float(np.nanmean(v))]


# ── output helpers ───────────────────────────────────────────────────────

class Numbers:
    def __init__(self):
        self.items = {}

    def set(self, key, value):
        assert key not in self.items, f"duplicate key {key}"
        self.items[key] = str(value)

    def write(self, path):
        lines = ["%% Generated by scripts/make_paper_tables.py from the stored results.",
                 "%% Do not edit: rerun the script.",
                 r"\providecommand{\setval}[2]{\expandafter\gdef\csname val@#1\endcsname{#2}}"]
        lines += [rf"\setval{{{k}}}{{{v}}}" for k, v in sorted(self.items.items())]
        Path(path).write_text("\n".join(lines) + "\n")


def tabular(path, colspec, header, rows):
    out = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    out += header
    out.append(r"\midrule")
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(out) + "\n")


def bold(s, on):
    return rf"\textbf{{{s}}}" if on else s


# ── the numbers quoted in the text ───────────────────────────────────────

def numbers(P, N):
    for name, p in P.items():
        N.set(f"{name}.assets", int(p.info.assets))
        N.set(f"{name}.sessions", fint(p.info.trading_sessions))
        N.set(f"{name}.T", fint(p.info.total_observations))
        N.set(f"{name}.test", fint(p.summary["test_blocks"]))
        c = p.cond[p.cond.estimator == "subsampled"].iloc[0]
        N.set(f"{name}.cond", f"{c.cond_median:.0f}")
        N.set(f"{name}.floored", f"{100 * c.pd_regularized_frac:.2f}")
        for b, s in enumerate(p.anchors["phase_factors"]):
            N.set(f"{name}.s{b + 1}", f"{s:.2f}")
        N.set(f"{name}.integrity", f"{p.csum['integrity_max_abs_diff']:.0e}".replace("e-0", "e-"))
        for stem, key in (("ngf", "ngfS"), ("vech", "vechS"), ("spdsru", "sruS")):
            ep = p.epochs(stem)
            N.set(f"{name}.{key}.epmin", min(ep))
            N.set(f"{name}.{key}.epmax", max(ep))
            for h in HZ:
                ps = p.per_seed(stem, h)
                N.set(f"{name}{h}.{key}.sd", f3(float(np.std(ps, ddof=1))))
                N.set(f"{name}{h}.{key}.min", f3(float(ps.min())))
                N.set(f"{name}{h}.{key}.max", f3(float(ps.max())))
        for stem, key in (("ngf", "ngf"), ("vech", "vech"), ("spdsru", "sru")):
            ep = p.epochs(stem, "original")
            if ep:
                N.set(f"{name}.{key}.epmin", min(ep))
                N.set(f"{name}.{key}.epmax", max(ep))
        ep = p.epochs("fc", "fc_original")
        if ep:
            limit = json.load(open(p.root / p.spec["fc_original"]
                                   / "config_snapshot.json"))["epochs"]
            N.set(f"{name}.fc.epmin", min(ep))
            N.set(f"{name}.fc.epmax", max(ep))
            N.set(f"{name}.fc.ncap", sum(1 for e in ep if e >= limit))
        for key in ("vech", "sru"):
            for h in HZ:
                q = p.cap300(key, h)
                if q is not None:
                    N.set(f"{name}{h}.{key}300.q", f3(q))
                    N.set(f"{name}{h}.{key}300.diffabs",
                          f2(abs(q - p.q(S[key], h))))
        for key in ("fcFS", "fcS"):
            s = p.fc_summary(key)
            if s is None:
                continue
            g, b = s["learned_gamma_per_seed"], s["mean_beta_per_seed"]
            N.set(f"{name}.{key}.gmin", f"{min(g):.3f}")
            N.set(f"{name}.{key}.gmax", f"{max(g):.3f}")
            N.set(f"{name}.{key}.bmin", f2(min(b)))
            N.set(f"{name}.{key}.bmax", f2(max(b)))
            N.set(f"{name}.{key}.epmin", min(s["epochs"]))
            N.set(f"{name}.{key}.epmax", max(s["epochs"]))
            N.set(f"{name}.{key}.ninit", sum(1 for e in s["epochs"] if e <= 16))
        for h in HZ:
            k = f"{name}{h}"
            N.set(f"{k}.dlam", f"{p.anchors['diurnal_lambda'][str(h)]:.2f}")
            rows, best, zlabel = p.zero_parameter(h)
            N.set(f"{k}.Z.q", f3(best.test_qlike))
            N.set(f"{k}.Z.val", f3(best.val_qlike))
            N.set(f"{k}.Z.beta", f2(best.beta))
            N.set(f"{k}.Z.lam", best.variant.split("=")[1])
            N.set(f"{k}.Z.name", Z_NAMES[(best.partner, best.anchor)])
            N.set(f"{k}.Z.dmD", fdm(p.dm(zlabel, S["dew"], h)[0]))
            N.set(f"{k}.Z.dmE", fdm(p.dm(zlabel, S["ewma"], h)[0]))
            N.set(f"{k}.Z.gmv", f"{1e3 * p.row(zlabel, h).gmv_var_ann:.3f}")
            for key, label in S.items():
                if not p.has(label):
                    continue
                r = p.row(label, h)
                N.set(f"{k}.{key}.q", f3(r.qlike))
                d, pv = p.dm(label, S["dew"], h)
                N.set(f"{k}.{key}.dmD", fdm(d))
                N.set(f"{k}.{key}.pD", fp(pv))
                d, pv = p.dm(label, S["ewma"], h)
                N.set(f"{k}.{key}.dmE", fdm(d))
                N.set(f"{k}.{key}.pE", fp(pv))
                d, pv = p.dm(label, zlabel, h)
                N.set(f"{k}.{key}.dmZ", fdm(d))
                N.set(f"{k}.{key}.pZ", fp(pv))
                N.set(f"{k}.{key}.gmv", f"{1e3 * r.gmv_var_ann:.3f}")
                N.set(f"{k}.{key}.to", f2(r.gmv_turnover))
                N.set(f"{k}.{key}.ecE", fdm(getattr(r, "ec_vs_ewma", np.nan)))
                N.set(f"{k}.{key}.mcsI", f3(p.mcs_p(label, h, "individual")))
                N.set(f"{k}.{key}.mcsC", f3(p.mcs_p(label, h)))
            # pairs of single forecasters
            for a, b in (("ngfS", "vechS"), ("sruS", "fcFS"), ("sruS", "fcS"),
                         ("fcFS", "fcS"), ("ngfS", "ngf"), ("sruS", "sru"),
                         ("vechS", "vech"), ("fcFS", "fc"), ("ngfS", "ewma"),
                         ("vechS", "ewma"), ("vech", "ngf"), ("vech", "ewma"),
                         ("sru", "ewma"), ("dew", "ewma"), ("fcFS", "dew"),
                         ("sruS", "dew"), ("ngf", "vech"), ("fc", "ewma")):
                if p.has(S[a]) and p.has(S[b]):
                    d, pv = p.dm(S[a], S[b], h)
                    N.set(f"{k}.dm.{a}:{b}", fdm(d))
                    N.set(f"{k}.p.{a}:{b}", fp(pv))
                    N.set(f"{k}.diff.{a}:{b}", f2(p.q(S[a], h) - p.q(S[b], h)))
            # absolute differences, the benchmark against the diurnal smoother,
            # and losses relative to the unadjusted smoother
            for a, b in (("ngfS", "ngf"), ("sruS", "sru"), ("vechS", "vech"),
                         ("dew", "ewma"), ("fcFS", "dew"), ("sruS", "dew")):
                if p.has(S[a]) and p.has(S[b]):
                    N.set(f"{k}.diffabs.{a}:{b}", f2(abs(p.q(S[a], h) - p.q(S[b], h))))
            N.set(f"{k}.diffabs.Z:dew", f2(abs(best.test_qlike - p.q(S["dew"], h))))
            N.set(f"{k}.diffabs.Z:ewma", f2(abs(best.test_qlike - p.q(S["ewma"], h))))
            for key in ("ngfS", "vechS", "sruS", "dew"):
                N.set(f"{k}.ratio.{key}", f3(p.q(S[key], h) / p.q(S["ewma"], h)))
            pos_e = p.by_position(S["ewma"], h)[:5]
            pos_v = p.by_position(S["vech"], h)[:5] if p.has(S["vech"]) else None
            N.set(f"{k}.ewma.pos2to5", f2(float(np.mean(pos_e[1:]))))
            if pos_v is not None:
                N.set(f"{k}.vech.pos2to5", f2(float(np.mean(pos_v[1:]))))
            # the rank-k representation of the smoother's forecast
            t3 = p.two[(p.two.horizon == h) & (p.two.partner == "Pi_3(EWMA)")]
            if len(t3):
                q3 = float(t3.partner_test_qlike.iloc[0])
                N.set(f"{k}.pi3.q", f3(q3))
                N.set(f"{k}.pi3.loss", f2(q3 - p.q(S["ewma"], h)))
                N.set(f"{k}.diffabs.ngfS:dew", f2(abs(p.q(S["ngfS"], h) - p.q(S["dew"], h))))
            # two-way combinations of the estimated partners
            for key in ("ngfS", "vechS", "sruS", "ngf", "vech", "sru"):
                if not p.has(S[key]):
                    continue
                for anchor in (None, "EWMA", "diurnal EWMA"):
                    r, label = p.two_way(S[key], h, anchor)
                    tag = f"{k}.{key}+{'best' if anchor is None else ANCH[anchor]}"
                    N.set(f"{tag}.q", f3(r.test_qlike))
                    N.set(f"{tag}.beta", f2(r.beta))
                    N.set(f"{tag}.dmA", fdm(r.dm_vs_anchor))
                    N.set(f"{tag}.dmP", fdm(r.dm_vs_partner))
                    d, pv = p.dm(label, zlabel, h)
                    N.set(f"{tag}.dmZ", fdm(d))
                    N.set(f"{tag}.pZ", fp(pv))
                    N.set(f"{tag}.gmv", f"{1e3 * p.row(label, h).gmv_var_ann:.3f}")
                    N.set(f"{tag}.mcsC", f3(p.mcs_p(label, h)))
                    N.set(f"{tag}.to", f2(p.row(label, h).gmv_turnover))
                    N.set(f"{tag}.ecE", fdm(p.row(label, h).ec_vs_ewma))
                    N.set(f"{tag}.val", f3(r.val_qlike))
                    if anchor is None:
                        N.set(f"{tag}.anchor", ANCH_NAME[r.anchor])
            # three-way combinations
            for a, b in (("ngfS", "sruS"), ("ngfS", "vechS"), ("ngf", "sru"), ("ngf", "vech")):
                if not (p.has(S[a]) and p.has(S[b])):
                    continue
                for anchor in (None, "EWMA", "diurnal EWMA"):
                    r, label = p.three_way(S[a], S[b], h, anchor)
                    tag = f"{k}.{a}+{b}+{'best' if anchor is None else ANCH[anchor]}"
                    N.set(f"{tag}.q", f3(r.test_qlike))
                    N.set(f"{tag}.wa", f2(r.w_a))
                    N.set(f"{tag}.wb", f2(r.w_b))
                    N.set(f"{tag}.wc", f2(r.w_anchor))
                    N.set(f"{tag}.dmB", fdm(r.dm_vs_two_way_b))
                    N.set(f"{tag}.pB", fp(r.p_vs_two_way_b))
                    N.set(f"{tag}.dmA", fdm(r.dm_vs_two_way_a))
                    d, pv = p.dm(label, zlabel, h)
                    N.set(f"{tag}.dmZ", fdm(d))
                    N.set(f"{tag}.pZ", fp(pv))
                    N.set(f"{tag}.gmv", f"{1e3 * p.row(label, h).gmv_var_ann:.3f}")
                    N.set(f"{tag}.ecE", fdm(p.row(label, h).ec_vs_ewma))
                    N.set(f"{tag}.mcsC", f3(p.mcs_p(label, h)))
                    N.set(f"{tag}.val", f3(r.val_qlike))
                    N.set(f"{tag}.to", f2(p.row(label, h).gmv_turnover))
                    if anchor is None:
                        N.set(f"{tag}.anchor", ANCH_NAME[r.anchor])
            # the best series of all and the confidence sets
            sub = p.series[(p.series.horizon == h) & (p.series.series != S["grouseS"])]
            best_all = sub.sort_values("qlike").iloc[0]
            N.set(f"{k}.best.q", f3(best_all.qlike))
            for design, tag in (("individual", "I"), ("with combinations", "C")):
                members, n = p.mcs_set(h, design)
                N.set(f"{k}.mcs{tag}.n", len(members))
                N.set(f"{k}.mcs{tag}.of", n)
            # loss by block position
            for key in ("ewma", "dew", "ngf", "vech", "sru", "ngfS", "vechS", "sruS", "fcFS"):
                if p.has(S[key]):
                    for b, v in enumerate(p.by_position(S[key], h)[:5]):
                        N.set(f"{k}.{key}.pos{b + 1}", f2(v))
            # the tracker left out of the confidence sets
            if p.has(S["grouseS"]):
                N.set(f"{k}.grouseS.maxloss",
                      fint(round(float(p.loss[h][S["grouseS"]].max()))))

    for key, stem in (("ngfS", "ngf"), ("vechS", "vech"), ("sruS", "spdsru")):
        eps = [e for p in P.values() for e in p.epochs(stem)]
        N.set(f"all.{key}.epmin", min(eps))
        N.set(f"all.{key}.epmax", max(eps))

    # how often the filter is selected, and adds, in a three-way combination
    for h in HZ:
        n = npos = nsig = nworse = 0
        for p in P.values():
            for r in p.tri[p.tri.horizon == h].itertuples():
                n += 1
                if r.w_a > 1e-9:
                    npos += 1
                    nsig += int(r.dm_vs_two_way_b < 0 and r.p_vs_two_way_b < 0.05)
                    nworse += int(r.dm_vs_two_way_b > 0 and r.p_vs_two_way_b < 0.05)
        N.set(f"all{h}.tri.n", n)
        N.set(f"all{h}.tri.npos", npos)
        N.set(f"all{h}.tri.nsig", nsig)
        N.set(f"all{h}.tri.nworse", nworse)

    # portfolio variance relative to the unadjusted smoother, in per cent
    for key, v in list(N.items.items()):
        if key.endswith(".gmv") and not key.endswith(".ewma.gmv"):
            base = float(N.items[key.split(".")[0] + ".ewma.gmv"])
            N.set(key + "pct", f"{abs(100.0 * (float(v) / base - 1.0)):.1f}")


# ── main-paper tables ────────────────────────────────────────────────────

def table_data(P, out):
    rows = []
    for name, p in P.items():
        c = p.cond[p.cond.estimator == "subsampled"].iloc[0]
        s = p.anchors["phase_factors"]
        rows.append([name, str(int(p.info.assets)), fint(p.info.trading_sessions),
                     fint(p.info.total_observations), fint(p.summary["test_blocks"]),
                     f"{c.cond_median:.0f}", f"{100 * c.pd_regularized_frac:.2f}"]
                    + [f"{x:.2f}" for x in s])
    tabular(out / "table_data.tex", "lrrrrrrrrrrr",
            [r" & & & & & & & \multicolumn{5}{c}{Phase factor $s_b$, block $b$} \\",
             r"\cmidrule(lr){8-12}",
             r"Panel & $N$ & Sessions & Blocks & Test & Cond. & Floor (\%) & 1 & 2 & 3 & 4 & 5 \\"],
            rows)


def table_position(P, out):
    keys = ("ewma", "dew", "ngf", "vech", "sru")
    rows = []
    for name in ("A", "B"):
        p = P[name]
        rows.append(rf"\multicolumn{{{len(keys) + 1}}}{{l}}{{\emph{{Panel {name}}}}} \\")
        cols = [p.by_position(S[k], 1) for k in keys]
        for b in range(6):
            lab = ["1 (opening)", "2", "3", "4", "5 (closing)", "All blocks"][b]
            vals = [c[b] for c in cols]
            rows.append([lab] + [bold(f2(v), v == min(vals)) for v in vals])
        if name == "A":
            rows.append(r"\addlinespace")
    tabular(out / "table_position.tex", "l" + "r" * len(keys),
            ["Block & " + " & ".join(DISPLAY[k] for k in keys) + r" \\"], rows)


SINGLE_ROWS = [("raw", "ewma"), ("raw", "dew"), ("sep", None),
               ("raw", "lw"), ("raw", "dccnl"), ("raw", "har"), ("raw", "pet"),
               ("raw", "ngf"), ("raw", "vech"), ("raw", "sru"), ("raw", "fc"),
               ("sep", None),
               ("seas", "lwS"), ("seas", "dccnlS"), ("seas", "harS"), ("seas", "petS"),
               ("seas", "ngfS"), ("seas", "vechS"), ("seas", "sruS"),
               ("seas", "fcFS"), ("seas", "fcS")]


def table_single(P, out):
    rows = [r"\multicolumn{7}{l}{\emph{Smoothers}} \\"]
    for kind, key in SINGLE_ROWS:
        if kind == "sep":
            head = ("Fitted to the original covariance" if len(rows) < 5
                    else "Fitted to the deseasonalized covariance")
            rows += [r"\addlinespace", rf"\multicolumn{{7}}{{l}}{{\emph{{{head}}}}} \\"]
            continue
        cells = [DISPLAY[key]]
        for name in ("A", "B", "C"):
            p = P[name]
            for h in HZ:
                if not p.has(S[key]):
                    cells.append("--")
                    continue
                q = p.q(S[key], h)
                d, pv = p.dm(S[key], S["dew"], h)
                star = r"$^{\ast}$" if (np.isfinite(d) and d < 0 and pv < 0.05) else ""
                inset = p.mcs_p(S[key], h, "individual") >= 0.10
                cells.append(bold(f3(q), inset) + star)
        rows.append(cells)
    tabular(out / "table_single.tex", "l" + "r" * 6,
            [r" & \multicolumn{2}{c}{Panel A} & \multicolumn{2}{c}{Panel B} & \multicolumn{2}{c}{Panel C} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Forecaster & $h=1$ & $h=5$ & $h=1$ & $h=5$ & $h=1$ & $h=5$ \\"], rows)


def table_zero(P, out):
    rows = []
    for name, p in P.items():
        for h in HZ:
            cand, best, zlabel = p.zero_parameter(h)
            d, _ = p.dm(zlabel, S["dew"], h)
            de, _ = p.dm(zlabel, S["ewma"], h)
            rows.append([name, str(h), Z_NAMES[(best.partner, best.anchor)],
                         best.variant.split("=")[1], f2(best.beta),
                         f3(best.val_qlike), f3(best.test_qlike),
                         f3(p.q(S["dew"], h)), f"${fdm(d)}$", f"${fdm(de)}$"])
        if name != "C":
            rows.append(r"\addlinespace")
    tabular(out / "table_zero.tex", "lllrrrrrrr",
            [r" & & & & & \multicolumn{2}{c}{QLIKE of Z} & Diurnal & \multicolumn{2}{c}{DM of Z against} \\",
             r"\cmidrule(lr){6-7}\cmidrule(lr){9-10}",
             r"Panel & $h$ & Combination Z & $\lambda_2$ & Weight & Val. & Test & EWMA & Diurnal & EWMA \\"],
            rows)


def table_two(P, out):
    rows = []
    for name, p in P.items():
        for h in HZ:
            _, _, zlabel = p.zero_parameter(h)
            for i, key in enumerate(("ngfS", "vechS", "sruS")):
                r, label = p.two_way(S[key], h)
                d, pv = p.dm(label, zlabel, h)
                inset = p.mcs_p(label, h) >= 0.10
                rows.append([name if (i == 0 and h == 1) else "",
                             str(h) if i == 0 else "", DISPLAY[key],
                             ANCH_NAME[r.anchor], f2(r.beta),
                             f3(r.partner_test_qlike), bold(f3(r.test_qlike), inset),
                             f3(p.q(zlabel, h)), f"${fdm(r.dm_vs_anchor)}$",
                             f"${fdm(d)}$", fp(pv)])
        if name != "C":
            rows.append(r"\addlinespace")
    tabular(out / "table_two.tex", "lllllrrrrrr",
            [r" & & & & & \multicolumn{3}{c}{Test QLIKE} & \multicolumn{3}{c}{DM of the combination} \\",
             r"\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"Panel & $h$ & Partner & Smoother & Weight & Partner & Comb. & Z & vs smoother & vs Z & $p$ \\"],
            rows)


def table_three(P, out):
    """The filter added to SPD-SRU + smoother, with either smoother. The
    smoother that the validation sample selects for the three-way combination
    is marked; where the filter has weight zero the two rows differ by the
    resolution of the weight grids only and no test is reported."""
    rows = []
    for name, p in P.items():
        for h in HZ:
            _, _, zlabel = p.zero_parameter(h)
            chosen, _ = p.three_way(S["ngfS"], S["sruS"], h)
            for i, anchor in enumerate(("EWMA", "diurnal EWMA")):
                r, label = p.three_way(S["ngfS"], S["sruS"], h, anchor)
                d, pv = p.dm(label, zlabel, h)
                inset = p.mcs_p(label, h) >= 0.10
                mark = r"$^{\mathrm{v}}$" if r.anchor == chosen.anchor else ""
                zero = float(r.w_a) < 1e-9
                rows.append([name if (i == 0 and h == 1) else "",
                             str(h) if i == 0 else "",
                             ANCH_NAME[r.anchor] + mark,
                             f2(r.w_a), f2(r.w_b), f2(r.w_anchor),
                             f3(r.two_way_b_test), bold(f3(r.test_qlike), inset),
                             "--" if zero else f"${fdm(r.dm_vs_two_way_b)}$",
                             "--" if zero else fp(r.p_vs_two_way_b),
                             f"${fdm(d)}$", fp(pv)])
        if name != "C":
            rows.append(r"\addlinespace")
    tabular(out / "table_three.tex", "lllrrrrrrrrr",
            [r" & & & \multicolumn{3}{c}{Weights} & \multicolumn{2}{c}{Test QLIKE} & \multicolumn{2}{c}{DM vs without} & \multicolumn{2}{c}{DM vs Z} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
             r"Panel & $h$ & Smoother & Filter & SPD-SRU & Sm. & Without & With & the filter & $p$ & stat. & $p$ \\"],
            rows)


def headline_series(p, h):
    """Key series of the confidence-set and portfolio tables:
    (display name, series label)."""
    _, _, zlabel = p.zero_parameter(h)
    out = [("EWMA(0.94)", S["ewma"]), ("Diurnal EWMA", S["dew"]),
           ("Two smoothers (Z)", zlabel),
           (r"NGF$^{\dagger}$", S["ngfS"]), (r"vech-GRU$^{\dagger}$", S["vechS"]),
           (r"SPD-SRU$^{\dagger}$", S["sruS"]),
           (r"NGF-FC (frozen)$^{\dagger}$", S["fcFS"])]
    for key, nm in (("sruS", "SPD-SRU"), ("vechS", "vech-GRU"), ("ngfS", "NGF")):
        _, label = p.two_way(S[key], h)
        out.append((rf"{nm}$^{{\dagger}}$ + smoother", label))
    for b, nm in (("sruS", "SPD-SRU"), ("vechS", "vech-GRU")):
        _, label = p.three_way(S["ngfS"], S[b], h)
        out.append((rf"NGF$^{{\dagger}}$ + {nm}$^{{\dagger}}$ + smoother", label))
    return out


def table_mcs(P, out):
    names = [n for n, _ in headline_series(P["A"], 1)]
    rows = []
    for i, nm in enumerate(names):
        cells = [nm]
        for name in ("A", "B", "C"):
            for h in HZ:
                label = headline_series(P[name], h)[i][1]
                pv = P[name].mcs_p(label, h)
                cells.append(bold(f3(pv), np.isfinite(pv) and pv >= 0.10))
        rows.append(cells)
    cells = ["Members / candidates"]
    for name in ("A", "B", "C"):
        for h in HZ:
            members, n = P[name].mcs_set(h)
            cells.append(f"{len(members)} / {n}")
    rows += [r"\addlinespace", cells]
    tabular(out / "table_mcs.tex", "l" + "r" * 6,
            [r" & \multicolumn{2}{c}{Panel A} & \multicolumn{2}{c}{Panel B} & \multicolumn{2}{c}{Panel C} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Series & $h=1$ & $h=5$ & $h=1$ & $h=5$ & $h=1$ & $h=5$ \\"], rows)


def table_gmv(P, out):
    names = [n for n, _ in headline_series(P["A"], 1)]
    rows = []
    for i, nm in enumerate(names):
        cells = [nm]
        for name in ("A", "B", "C"):
            p = P[name]
            label = headline_series(p, 1)[i][1]
            r = p.row(label, 1)
            ec = getattr(r, "ec_vs_ewma", np.nan)
            cells += [f"{1e3 * r.gmv_var_ann:.3f}", f2(r.gmv_turnover),
                      "--" if label == S["ewma"] else f"${fdm(ec)}$"]
        rows.append(cells)
    tabular(out / "table_gmv.tex", "l" + "r" * 9,
            [r" & \multicolumn{3}{c}{Panel A} & \multicolumn{3}{c}{Panel B} & \multicolumn{3}{c}{Panel C} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"Series & Var. & Turn. & EC & Var. & Turn. & EC & Var. & Turn. & EC \\"], rows)


# ── supplement tables ────────────────────────────────────────────────────

def table_s_all(P, out):
    """Every single forecaster of each panel."""
    for name, p in P.items():
        sub = p.series[p.series.kind.isin(["model", "anchor", "reference"])]
        order = sub[sub.horizon == 1].sort_values("qlike").series.tolist()
        inv = {v: k for k, v in S.items()}
        rows = []
        for label in order:
            key = inv.get(label)
            nm = DISPLAY.get(key, label) + (
                r"$^{\dagger}$" if key and key.endswith("S") and key != "ewmaS" else "")
            cells = [nm]
            for h in HZ:
                r = p.row(label, h)
                cells += [f3(r.qlike),
                          "--" if label == S["ewma"] else f"${fdm(p.dm(label, S['ewma'], h)[0])}$",
                          "--" if label == S["dew"] else f"${fdm(p.dm(label, S['dew'], h)[0])}$",
                          f3(p.mcs_p(label, h, "individual"))]
            rows.append(cells)
        tabular(out / f"table_s_all_{name}.tex", "l" + "r" * 8,
                [r" & \multicolumn{4}{c}{$h=1$} & \multicolumn{4}{c}{$h=5$} \\",
                 r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
                 r"Forecaster & QLIKE & vs EWMA & vs diurnal & MCS $p$ & QLIKE & vs EWMA & vs diurnal & MCS $p$ \\"],
                rows)


def partner_name(partner):
    inv = {v: k for k, v in S.items()}
    key = inv.get(partner)
    if key:
        return DISPLAY[key] + (r"$^{\dagger}$" if key.endswith("S") and key != "ewmaS" else "")
    return {"EWMA(second rate)": r"EWMA($\lambda_2$)",
            "diurnal EWMA(second rate)": r"Diurnal EWMA($\lambda_2$)",
            "Pi_3(EWMA)": r"$\Pi_3$(EWMA)"}.get(
                partner, partner.replace("_", r"\_"))


def table_s_two(P, out):
    """Every two-way combination of each panel."""
    for name, p in P.items():
        for h in HZ:
            _, _, zlabel = p.zero_parameter(h)
            t = p.two[p.two.horizon == h].sort_values(["anchor", "test_qlike"])
            rows, last = [], None
            for r in t.itertuples():
                if last is not None and r.anchor != last:
                    rows.append(r"\addlinespace")
                last = r.anchor
                label = f"{r.partner} + {r.anchor}"
                rows.append([partner_name(r.partner), ANCH_NAME[r.anchor], f2(r.beta),
                             f3(r.val_qlike), f3(r.partner_test_qlike), f3(r.test_qlike),
                             f3(r.test_qlike_half), f"${fdm(r.dm_vs_anchor)}$",
                             f"${fdm(r.dm_vs_partner)}$",
                             f"${fdm(p.dm(label, zlabel, h)[0])}$"])
            tabular(out / f"table_s_two_{name}{h}.tex", "llrrrrrrrr",
                    [r" & & & Val. & \multicolumn{3}{c}{Test QLIKE} & \multicolumn{3}{c}{DM of the combination against} \\",
                     r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
                     r"Partner & Smoother & Weight & QLIKE & Partner & Comb. & Equal & Smoother & Partner & Z \\"],
                    rows)


def table_s_three(P, out):
    rows = []
    for name, p in P.items():
        for h in HZ:
            _, _, zlabel = p.zero_parameter(h)
            t = p.tri[p.tri.horizon == h].copy()
            t["raw"] = ~t.model_a.str.contains("seasonal")
            for r in t.sort_values(["raw", "model_b", "anchor"]).itertuples():
                label = f"{r.model_a} + {r.model_b} + {r.anchor}"
                rows.append([name, str(h), partner_name(r.model_b), ANCH_NAME[r.anchor],
                             f2(r.w_a), f2(r.w_b), f2(r.w_anchor), f3(r.val_qlike),
                             f3(r.test_qlike), f"${fdm(r.dm_vs_two_way_a)}$",
                             f"${fdm(r.dm_vs_two_way_b)}$",
                             f"${fdm(p.dm(label, zlabel, h)[0])}$"])
        if name != "C":
            rows.append(r"\addlinespace")
    tabular(out / "table_s_three.tex", "llllrrrrrrrr",
            [r" & & Second & & \multicolumn{3}{c}{Weights} & Val. & Test & \multicolumn{3}{c}{DM against} \\",
             r"\cmidrule(lr){5-7}\cmidrule(lr){10-12}",
             r"Panel & $h$ & model & Smoother & Filter & Model & Sm. & QLIKE & QLIKE & Filter + sm. & Model + sm. & Z \\"],
            rows)


def table_s_zero(P, out):
    rows = []
    for name, p in P.items():
        for h in HZ:
            cand, best, _ = p.zero_parameter(h)
            for r in cand:
                chosen = r.partner == best.partner and r.anchor == best.anchor
                rows.append([name, str(h), Z_NAMES[(r.partner, r.anchor)],
                             r.variant.split("=")[1], f2(r.beta),
                             bold(f3(r.val_qlike), chosen), f3(r.test_qlike),
                             f"${fdm(r.dm_vs_anchor)}$"])
        if name != "C":
            rows.append(r"\addlinespace")
    tabular(out / "table_s_zero.tex", "lllrrrrr",
            [r"Panel & $h$ & Combination & $\lambda_2$ & Weight & Val. QLIKE & Test QLIKE & DM vs smoother \\"],
            rows)


def table_s_mcs(P, out):
    """Confidence-set p-values of the headline series by window."""
    for h in HZ:
        names = [n for n, _ in headline_series(P["A"], h)]
        rows = []
        for i, nm in enumerate(names):
            cells = [nm]
            for name in ("A", "B", "C"):
                label = headline_series(P[name], h)[i][1]
                for w in ("SP1", "SP2", "SP3"):
                    pv = P[name].mcs_p(label, h, window=w)
                    cells.append(bold(f2(pv), np.isfinite(pv) and pv >= 0.10))
            rows.append(cells)
        tabular(out / f"table_s_mcs_h{h}.tex", "l" + "r" * 9,
                [r" & \multicolumn{3}{c}{Panel A} & \multicolumn{3}{c}{Panel B} & \multicolumn{3}{c}{Panel C} \\",
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
                 r"Series & SP1 & SP2 & SP3 & SP1 & SP2 & SP3 & SP1 & SP2 & SP3 \\"], rows)


def table_s_hac(P, out):
    """Headline tests against Z under other HAC truncation lags."""
    rows = []
    for name, p in P.items():
        for h in HZ:
            _, _, zlabel = p.zero_parameter(h)
            L = p.loss[h]
            picks = [(r"NGF-FC (frozen)$^{\dagger}$", S["fcFS"]),
                     (r"SPD-SRU$^{\dagger}$", S["sruS"])]
            _, lab = p.two_way(S["sruS"], h)
            picks.append((r"SPD-SRU$^{\dagger}$ + smoother", lab))
            _, lab = p.three_way(S["ngfS"], S["sruS"], h)
            picks.append((r"NGF$^{\dagger}$ + SPD-SRU$^{\dagger}$ + smoother", lab))
            for i, (nm, label) in enumerate(picks):
                a, b = L[label].to_numpy(), L[zlabel].to_numpy()
                rows.append([name if (i == 0 and h == 1) else "", str(h) if i == 0 else "", nm,
                             f"${fdm(dm_lag(a, b, h, max(h - 1, 1)))}$"]
                            + [f"${fdm(dm_lag(a, b, h, l))}$" for l in HAC_LAGS])
        if name != "C":
            rows.append(r"\addlinespace")
    tabular(out / "table_s_hac.tex", "lllrrrr",
            [r" & & & \multicolumn{4}{c}{DM against Z, Newey--West lag} \\",
             r"\cmidrule(lr){4-7}",
             r"Panel & $h$ & Series & $\max(h-1,1)$ & 8 & 25 & 50 \\"], rows)


def table_s_seeds(P, out):
    rows = []
    for name, p in P.items():
        for stem, key in (("ngf", "ngfS"), ("vech", "vechS"), ("spdsru", "sruS")):
            ep = p.epochs(stem)
            cells = [name, DISPLAY[key] + r"$^{\dagger}$", f"{min(ep)}--{max(ep)}"]
            for h in HZ:
                ps = p.per_seed(stem, h)
                cells += [f3(float(ps.mean())), f3(float(np.std(ps, ddof=1))),
                          f"{ps.min():.3f}--{ps.max():.3f}"]
            rows.append(cells)
        if name != "C":
            rows.append(r"\addlinespace")
    tabular(out / "table_s_seeds.tex", "lllrrlrrl",
            [r" & & & \multicolumn{3}{c}{$h=1$} & \multicolumn{3}{c}{$h=5$} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             r"Panel & Model & Epochs & Mean & SD & Range & Mean & SD & Range \\"], rows)


def table_s_fc(P, out):
    rows = []
    for name, p in P.items():
        for key in ("fcFS", "fcS"):
            s = p.fc_summary(key)
            if s is None:
                continue
            g, b, e = s["learned_gamma_per_seed"], s["mean_beta_per_seed"], s["epochs"]
            rows.append([name, "Frozen" if key == "fcFS" else "Joint",
                         f"{min(e)}--{max(e)}", f"{min(g):.3f}--{max(g):.3f}",
                         f"{min(b):.2f}--{max(b):.2f}",
                         f3(p.q(S[key], 1)), f3(p.q(S[key], 5))])
    tabular(out / "table_s_fc.tex", "lllllrr",
            [r"Panel & Recipe & Epochs & Smoother rate $\gamma$ & Mean weight $\bar\beta$ & QLIKE $h=1$ & QLIKE $h=5$ \\"],
            rows)


def table_s_position(P, out):
    """Loss by block position of the models fitted to the deseasonalized
    covariance, all panels."""
    keys = ("dew", "ngfS", "vechS", "sruS", "fcFS")
    for h in HZ:
        rows = []
        for name, p in P.items():
            rows.append(rf"\multicolumn{{{len(keys) + 2}}}{{l}}{{\emph{{Panel {name}}}}} \\")
            _, _, zlabel = p.zero_parameter(h)
            cols = [p.by_position(S[k], h) for k in keys] + [p.by_position(zlabel, h)]
            for b in range(6):
                lab = ["1 (opening)", "2", "3", "4", "5 (closing)", "All blocks"][b]
                vals = [c[b] for c in cols]
                rows.append([lab] + [bold(f2(v), v == min(vals)) for v in vals])
            if name != "C":
                rows.append(r"\addlinespace")
        tabular(out / f"table_s_position_h{h}.tex", "l" + "r" * (len(keys) + 1),
                ["Block & " + " & ".join(
                    DISPLAY[k] + (r"$^{\dagger}$" if k.endswith("S") and k != "ewmaS" else "")
                    for k in keys) + r" & Z \\"], rows)


def table_s_frob(P, out):
    names = [n for n, _ in headline_series(P["A"], 1)]
    rows = []
    for i, nm in enumerate(names):
        cells = [nm]
        for name in ("A", "B", "C"):
            p = P[name]
            for h in HZ:
                label = headline_series(p, h)[i][1]
                r = p.row(label, h)
                base = p.row(S["ewma"], h).frobenius
                d = getattr(r, "dm_frob_vs_ewma", np.nan)
                cells.append(f"{r.frobenius / base:.3f}"
                             + ("" if label == S["ewma"] else f" (${fdm(d)}$)"))
        rows.append(cells)
    tabular(out / "table_s_frob.tex", "l" + "r" * 6,
            [r" & \multicolumn{2}{c}{Panel A} & \multicolumn{2}{c}{Panel B} & \multicolumn{2}{c}{Panel C} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Series & $h=1$ & $h=5$ & $h=1$ & $h=5$ & $h=1$ & $h=5$ \\"], rows)


def figure_data(P, out):
    """Everything the figures plot, so the figure script needs no access
    to the results stores."""
    D = {"phase": {n: p.anchors["phase_factors"] for n, p in P.items()},
         "position": {}, "single": {}, "sweep": {}, "combo": {}, "filter": {},
         "gmv": {}}
    for name in ("A", "B"):
        D["position"][name] = {k: P[name].by_position(S[k], 1)
                               for k in ("ewma", "dew", "ngf", "vech", "sru")}
    single = ("ewma", "lwS", "petS", "ngfS", "vechS", "sruS", "fcFS")
    for name, p in P.items():
        D["single"][name], D["combo"][name], D["filter"][name] = {}, {}, {}
        for h in HZ:
            _, best, zlabel = p.zero_parameter(h)
            zq = p.q(zlabel, h)
            D["single"][name][str(h)] = {
                "diurnal": p.q(S["dew"], h), "z": zq,
                "values": {k: p.q(S[k], h) for k in single if p.has(S[k])},
                "in_set": {k: bool(p.mcs_p(S[k], h, "individual") >= 0.10)
                           for k in single if p.has(S[k])}}
            combo = {"fcFS": p.q(S["fcFS"], h), "sruS": p.q(S["sruS"], h)}
            dmz = {"fcFS": p.dm(S["fcFS"], zlabel, h)[0],
                   "sruS": p.dm(S["sruS"], zlabel, h)[0]}
            for key in ("ngfS", "vechS", "sruS"):
                r, label = p.two_way(S[key], h)
                combo[f"{key}+sm"] = float(r.test_qlike)
                dmz[f"{key}+sm"] = p.dm(label, zlabel, h)[0]
            for b in ("sruS", "vechS"):
                r, label = p.three_way(S["ngfS"], S[b], h)
                combo[f"ngfS+{b}+sm"] = float(r.test_qlike)
                dmz[f"ngfS+{b}+sm"] = p.dm(label, zlabel, h)[0]
            D["combo"][name][str(h)] = {"z": zq, "values": combo, "dm_vs_z": dmz}
            filt = {}
            for b in ("sruS", "vechS"):
                r, _ = p.three_way(S["ngfS"], S[b], h)
                filt[b] = {"without": float(r.two_way_b_test), "with": float(r.test_qlike),
                           "dm": float(r.dm_vs_two_way_b), "w_filter": float(r.w_a)}
            filt["by_smoother"] = {}
            for anchor in ("EWMA", "diurnal EWMA"):
                r, _ = p.three_way(S["ngfS"], S["sruS"], h, anchor)
                filt["by_smoother"][anchor] = {
                    "without": float(r.two_way_b_test), "with": float(r.test_qlike),
                    "dm": float(r.dm_vs_two_way_b), "p": float(r.p_vs_two_way_b),
                    "w_filter": float(r.w_a)}
            filt["ratio_ngf"] = p.q(S["ngfS"], h) / p.q(S["ewma"], h)
            filt["ratio_vech"] = p.q(S["vechS"], h) / p.q(S["ewma"], h)
            filt["ratio_sru"] = p.q(S["sruS"], h) / p.q(S["ewma"], h)
            filt["ngf_minus_vech"] = p.q(S["ngfS"], h) - p.q(S["vechS"], h)
            filt["dm_ngf_vech"] = p.dm(S["ngfS"], S["vechS"], h)[0]
            D["filter"][name][str(h)] = filt
        D["sweep"][name] = {}
        for key in ("ngfS", "vechS", "sruS"):
            for anchor in ("EWMA", "diurnal EWMA"):
                t = p.sweep[(p.sweep.horizon == 1) & (p.sweep.partner == S[key])
                            & (p.sweep.anchor == anchor)].sort_values("beta")
                r, _ = p.two_way(S[key], 1, anchor)
                D["sweep"][name][f"{key}|{anchor}"] = {
                    "beta": t.beta.tolist(), "val": t.val_qlike.tolist(),
                    "test": t.test_qlike.tolist(), "selected": float(r.beta)}
        D["sweep"][name]["z"] = p.q(p.zero_parameter(1)[2], 1)
        D["gmv"][name] = {nm: {"var": float(p.row(label, 1).gmv_var_ann),
                               "turnover": float(p.row(label, 1).gmv_turnover)}
                          for nm, label in headline_series(p, 1)}
    with open(out / "figure_data.json", "w") as f:
        json.dump(D, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=".", help="repository root")
    ap.add_argument("--out", required=True, help="directory of the manuscript")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    P = {name: Panel(root, name) for name in PANELS}
    N = Numbers()
    numbers(P, N)
    N.write(out / "numbers.tex")
    for fn in (table_data, table_position, table_single, table_zero, table_two,
               table_three, table_mcs, table_gmv, table_s_all, table_s_two,
               table_s_three, table_s_zero, table_s_mcs, table_s_hac,
               table_s_seeds, table_s_fc, table_s_position, table_s_frob,
               figure_data):
        fn(P, out)
    print(f"{len(N.items)} numbers and the table fragments -> {out}")


if __name__ == "__main__":
    main()
