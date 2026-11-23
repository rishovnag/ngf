#!/usr/bin/env python3
"""Forecast-combination analysis of a panel: every forecaster combined
with a smoother, scored against both of its components, and every series
scored and tested.

For a partner forecast F and a smoother A the combination is

    H_b = (1 - b) F + b A,        b on a grid in [0, 1],

with b selected once per (partner, smoother, horizon) on the validation
sample by mean QLIKE (for an estimated partner, the mean over its seeds).
The grid contains 0 and 1, so the combination can select either
component. The test sample is used for scoring only.

Smoothers
    EWMA              RiskMetrics, cfg["ewma_lambda"]
    diurnal EWMA      EWMA of the deseasonalized covariance, rescaled by
                      the level factor of the target block; smoothing
                      constant selected on the validation sample
                      (ngf.baselines.diurnal_ewma_forecast)

Partners
    every model in <run>/forecasts/, written by scripts/run_experiments.py;
    the models of a run fitted to the deseasonalized covariance are
    labelled "NAME (seasonal)"
    --also-run DIR=SUFFIX       every model of a second run, labelled
                      "NAME (SUFFIX)", so that both versions of each
                      model enter one comparison
    Pi_k(EWMA)        the rank-k representation of the EWMA forecast
    EWMA(second rate), diurnal EWMA(second rate)
                      a smoother with a second smoothing constant, selected
                      jointly with the weight on the validation sample; the
                      candidates of the two-smoother benchmark Z

References (scored and tested, not combined)
    --reference LABEL=DIR[::MODEL]    the fused filter, from the runs of
                      scripts/run_fused.py

Three-way combinations w_1 F_1 + w_2 F_2 + w_3 A, on a simplex grid, of
the filter with each other estimated model of the same run test whether
a second estimated model adds to the first.

Every series is scored on the test sample under QLIKE and the Frobenius
loss, in a global-minimum-variance backtest with Engle-Colacito tests,
in pairwise Diebold-Mariano tests, and in model confidence sets (full
test sample and chronological sub-periods; single forecasters only, and
with the combinations).

Writes, under <out> (default {results_dir}/combinations):
    anchors.json         selected smoothing constants, level factors
    two_way.csv          one row per (partner, smoother, horizon)
    two_way_sweep.csv    validation and test QLIKE on the whole weight grid
    three_way.csv        one row per (pair, smoother, horizon)
    series.csv           every scored series: QLIKE, Frobenius, GMV, tests
    losses_h{h}.csv      test QLIKE by block of every series
    dm_pairs.csv         pairwise Diebold-Mariano statistics
    mcs.csv              model confidence sets
    summary.json         headline numbers and the integrity check

The forecasts must exist: run the drivers first, or regenerate
forecasts/ from stored weights (--reuse-ngf, --reuse; the two estimated
benchmarks have no stored weights and are re-estimated).

Panels A and B:
    python scripts/combination_analysis.py --config configs/panel_a.yaml \\
        --run results/panelA/original --also-run results/panelA/seasonal=seasonal \\
        --reference "NGF-FC=results/panelA/fc_original" \\
        --reference "NGF-FC (seasonal)=results/panelA/fc_seasonal::NGF-FC" \\
        --reference "NGF-FC (frozen, seasonal)=results/panelA/fc_frozen_seasonal::NGF-FC"
Panel C:
    python scripts/combination_analysis.py --config configs/panel_c.yaml \\
        --run results/panelC/seasonal \\
        --reference "NGF-FC (frozen, seasonal)=results/panelC/fc_frozen_seasonal::NGF-FC"
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from ngf.baselines import diurnal_ewma_forecast, ewma_forecast
from ngf.config import load_config, save_config_snapshot
from ngf.data import load_store
from ngf.evaluation import dm_test, mcs
from ngf.forecast_store import list_forecasts, load_forecasts
from ngf.labels import display
from ngf.train import splits

ESTIMATED = ("NGF", "Euclidean vech-GRU", "SPD-SRU")
SECOND_RATES = (0.80, 0.85, 0.90, 0.97, 0.98, 0.99)


# ── vectorized scoring ───────────────────────────────────────────────────

def qlike_batch(H: np.ndarray, S: np.ndarray, logdet_S=None) -> np.ndarray:
    """QLIKE of forecasts H (..., n, N, N) against targets S (n, N, N);
    the batched form of ngf.evaluation.qlike_np."""
    N = S.shape[-1]
    X = np.linalg.solve(H, np.broadcast_to(S, H.shape))
    sh, lh = np.linalg.slogdet(H)
    if logdet_S is None:
        ss, ls = np.linalg.slogdet(S)
        logdet_S = np.where(ss > 0, ls, np.nan)
    q = np.trace(X, axis1=-2, axis2=-1) - (logdet_S - lh) - N
    return np.where(sh > 0, q, np.nan)


def frobenius_batch(H: np.ndarray, S: np.ndarray) -> np.ndarray:
    D = H - S
    return np.sum(D * D, axis=(-2, -1))


def gmv_batch(H: np.ndarray, S: np.ndarray):
    """GMV weights from each forecast; returns the realized variance
    series (..., n) and the mean turnover (...), the batched form of
    ngf.evaluation.gmv_backtest."""
    N = S.shape[-1]
    x = np.linalg.solve(H, np.ones(H.shape[:-1] + (1,)))[..., 0]
    w = x / x.sum(-1, keepdims=True)
    var = np.einsum("...i,...ij,...j->...", w, np.broadcast_to(S, H.shape), w)
    to = np.abs(np.diff(w, axis=-2)).sum(-1).mean(-1)
    return var, to


def dm_lag(a: np.ndarray, b: np.ndarray, h: int, lag: int) -> float:
    """Diebold-Mariano statistic of ngf.evaluation.dm_test with the
    Newey-West truncation lag set by hand."""
    d = a - b
    d = d[np.isfinite(d)]
    n = len(d)
    dbar = d.mean()
    var = np.mean((d - dbar) ** 2)
    for l in range(1, lag + 1):
        var += 2 * (1 - l / (lag + 1)) * np.mean((d[l:] - dbar)
                                                 * (d[:-l] - dbar))
    stat = dbar / np.sqrt(max(var, 1e-300) / n)
    return float(stat * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n))


def pi_k(H: np.ndarray, k: int) -> np.ndarray:
    """Rank-k factor map: top-k eigenpairs plus the residual diagonal."""
    w, V = np.linalg.eigh(H)
    w, V = w[..., ::-1], V[..., ::-1]
    low = np.einsum("...ik,...k,...jk->...ij", V[..., :k], w[..., :k],
                    V[..., :k])
    resid = np.maximum(np.einsum("...ii->...i", H - low), 1e-10)
    out = low.copy()
    i = np.arange(H.shape[-1])
    out[..., i, i] += resid
    return out


# ── inputs ───────────────────────────────────────────────────────────────

def parse_spec(spec: str):
    """'LABEL=DIR[::MODEL]' -> (label, dir, model name in that store)."""
    label, rest = spec.split("=", 1)
    d, _, model = rest.partition("::")
    return label.strip(), Path(d.strip()), (model.strip() or label.strip())


def load_model(run_dir: Path, model: str, idx: np.ndarray, horizons):
    files = list_forecasts(run_dir)
    if model not in files:
        raise SystemExit(f"{run_dir}/forecasts has no model '{model}' "
                         f"(found: {sorted(files)}). Was the run made with "
                         f"the current scripts/run_experiments.py?")
    f = load_forecasts(files[model])
    if not np.array_equal(f["idx"], idx):
        raise SystemExit(f"{files[model]}: block index differs from the "
                         f"validation+test region of this configuration")
    return {h: f[h] for h in horizons}, [int(s) for s in f["seeds"]]


def run_is_seasonal(run_dir: Path) -> bool:
    """Whether a run was fitted to the deseasonalized covariance."""
    for name in ("config_snapshot.json", "summary.json"):
        p = Path(run_dir) / name
        if p.exists():
            with open(p) as f:
                if json.load(f).get("deseasonalize"):
                    return True
    return False


def stored_loss(run_dir: Path, model: str, h: int):
    safe = model.replace("/", "-").replace(" ", "_").replace(":", "-")
    p = run_dir / f"qlike_{safe}_h{h}.csv"
    return pd.read_csv(p)["qlike"].to_numpy() if p.exists() else None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None,
                    help="configuration of the panel (default: Panel A)")
    ap.add_argument("--run", required=True,
                    help="run directory of scripts/run_experiments.py")
    ap.add_argument("--also-run", action="append", default=[],
                    metavar="DIR=SUFFIX",
                    help="add every model of a second run, labelled "
                         "'NAME (SUFFIX)'")
    ap.add_argument("--reference", action="append", default=[],
                    metavar="LABEL=DIR[::MODEL]")
    ap.add_argument("--out", default=None)
    ap.add_argument("--beta-step", type=float, default=0.025)
    ap.add_argument("--tri-step", type=float, default=0.05)
    args = ap.parse_args()

    cfg = load_config(args.config)
    run = Path(args.run)
    out = (Path(args.out) if args.out
           else Path(cfg["results_dir"]) / "combinations")
    out.mkdir(parents=True, exist_ok=True)
    save_config_snapshot(cfg, str(out))
    horizons = tuple(cfg["horizons"])
    t_start = time.time()

    store = load_store(cfg["rcov_store"])
    Sig = store["rcov"]
    T, N, _ = Sig.shape
    tr_end, va_end = splits(T, cfg)
    idx = np.arange(tr_end, T)                   # validation + test
    n_val = va_end - tr_end
    VAL, TEST = slice(0, n_val), slice(n_val, len(idx))
    S_all = Sig[idx]
    ss, ls = np.linalg.slogdet(S_all)
    ld_all = np.where(ss > 0, ls, np.nan)
    S_val, S_test = S_all[VAL], S_all[TEST]
    ld_val, ld_test = ld_all[VAL], ld_all[TEST]
    test_idx = idx[TEST]
    bpy = cfg["blocks_per_session"] * 250
    print(f"T={T} | train<{tr_end} val<{va_end} test={len(test_idx)} | "
          f"run={run} | horizons={horizons}")

    # ── forecasts: the models of the run(s) and the references ──────────
    models, seeds_of, origin = {}, {}, {}
    groups = []                      # one {stored name: label} per run

    def add_run(d: Path, suffix: str):
        names = {}
        for name in list_forecasts(d):
            label = f"{name} ({suffix})" if suffix else name
            if label in models:
                raise SystemExit(f"duplicate series label '{label}'")
            models[label], seeds_of[label] = load_model(d, name, idx, horizons)
            origin[label] = (d, name)
            names[name] = label
        if not names:
            raise SystemExit(f"{d}/forecasts is empty or missing. Was the run "
                             f"made with the current scripts/run_experiments.py?")
        groups.append(names)

    add_run(run, "seasonal" if run_is_seasonal(run) else "")
    for spec in args.also_run:
        d, _, suffix = spec.rpartition("=")
        add_run(Path(d.strip()), suffix.strip())
    references = []
    for spec in args.reference:
        label, d, m = parse_spec(spec)
        models[label], seeds_of[label] = load_model(d, m, idx, horizons)
        origin[label] = (d, m)
        references.append(label)
    # estimated models: the ones with more than one seed
    estimated = [l for l in models
                 if l not in references and len(seeds_of[l]) > 1]
    print(f"models: {sorted(models)}")

    # ── integrity: stored forecasts reproduce the stored loss series ────
    integrity = {}
    for name, fc in models.items():
        d, m = origin[name]
        for h in horizons:
            ref = stored_loss(d, m, h)
            if ref is None:
                continue
            got = np.nanmean(qlike_batch(fc[h][:, TEST], S_test, ld_test), 0)
            err = float(np.nanmax(np.abs(got - ref)))
            integrity[f"{name} h={h}"] = err
            # a misaligned or stale store is off by O(1); the tolerance only
            # absorbs the rounding of two linear-algebra routes on
            # ill-conditioned forecasts
            if not err < 1e-6 * (1.0 + float(np.nanmax(np.abs(ref)))):
                raise SystemExit(
                    f"{name} h={h}: forecasts in {d}/forecasts do not "
                    f"reproduce {d}/qlike_*.csv (max |diff| {err:.3g})")
    print(f"integrity: {len(integrity)} stored loss series reproduced, "
          f"max |diff| {max(integrity.values(), default=0.0):.2e}")

    # ── anchors ─────────────────────────────────────────────────────────
    n_phase = cfg["blocks_per_session"]
    dfc, dinfo = diurnal_ewma_forecast(Sig, store["block_id"], tr_end, va_end,
                                       horizons, n_phase=n_phase)
    ew_full = ewma_forecast(Sig, cfg["ewma_lambda"], horizons)
    anchors = {"EWMA": {h: ew_full[h][idx][None] for h in horizons},
               "diurnal EWMA": {h: dfc[h][idx][None] for h in horizons}}
    if "EWMA" in models:
        chk = np.nanmax(np.abs(anchors["EWMA"][horizons[0]]
                               - models["EWMA"][horizons[0]]))
        assert chk < 1e-12, "EWMA anchor differs from the stored EWMA forecast"
    with open(out / "anchors.json", "w") as f:
        json.dump({"ewma_lambda": cfg["ewma_lambda"],
                   "diurnal_lambda": {str(h): dinfo["lambda"][h]
                                      for h in horizons},
                   "diurnal_val_qlike": {str(h): dinfo["val_qlike"][h]
                                         for h in horizons},
                   "phase_factors": [float(x) for x in
                                     dinfo["phase_factors"]]}, f, indent=2)
    print(f"diurnal EWMA: lambda {dinfo['lambda']}, phase factors "
          f"{np.round(dinfo['phase_factors'], 3)}")

    # ── partners (label -> list of (variant, forecasts)) ────────────────
    partners = {n: [("", models[n])] for n in models if n not in references}
    if "EWMA" not in models:         # a seasonal run has no EWMA on this scale
        partners["EWMA"] = [("", anchors["EWMA"])]
    partners[f"Pi_{cfg['k']}(EWMA)"] = [("", {
        h: pi_k(anchors["EWMA"][h], cfg["k"]) for h in horizons})]
    partners["EWMA(second rate)"] = [
        (f"lambda={lam}", {h: fc[h][idx][None] for h in horizons})
        for lam in SECOND_RATES
        for fc in [ewma_forecast(Sig, lam, horizons)]]
    fac = dinfo["phase_factors"][store["block_id"]][:, None, None]
    partners["diurnal EWMA(second rate)"] = [
        (f"lambda={lam}", {h: (fc[h] * fac)[idx][None] for h in horizons})
        for lam in SECOND_RATES
        for fc in [ewma_forecast(Sig / fac, lam, horizons)]]

    # ── series registry: scored on the test region ──────────────────────
    series = {}                      # (label, h) -> dict

    def register(label, h, H_test, kind, **meta):
        """H_test: (S, n_test, N, N). Seed-mean series, as every table."""
        q = qlike_batch(H_test, S_test, ld_test)
        var, to = gmv_batch(H_test, S_test)
        series[(label, h)] = {
            "kind": kind, "n_seeds": H_test.shape[0],
            "qlike": np.nanmean(q, 0), "qlike_seed": np.nanmean(q, 1),
            "qlike_all": q,
            "frob": np.nanmean(frobenius_batch(H_test, S_test), 0),
            "gmv_var": np.nanmean(var, 0), "turnover": float(np.mean(to)),
            **meta}

    for name, fc in models.items():
        for h in horizons:
            register(name, h, fc[h][:, TEST],
                     "reference" if name in references else "model")
    for aname, afc in anchors.items():
        if aname not in models:
            for h in horizons:
                register(aname, h, afc[h][:, TEST], "anchor")

    betas = np.round(np.arange(0.0, 1.0 + 1e-9, args.beta_step), 6)

    # ── two-way combinations ────────────────────────────────────────────
    sweep_rows, two_rows = [], []
    two_best = {}                    # (partner, anchor, h) -> (val, label)
    for (pname, variants), (aname, afc) in itertools.product(
            partners.items(), anchors.items()):
        if pname == aname:
            continue
        for h in horizons:
            A = afc[h]
            best = None
            for vname, fc in variants:
                F = fc[h]
                for b in betas:
                    Hb = (1.0 - b) * F + b * A
                    v = float(np.nanmean(qlike_batch(Hb[:, VAL], S_val,
                                                     ld_val)))
                    t = float(np.nanmean(qlike_batch(Hb[:, TEST], S_test,
                                                     ld_test)))
                    sweep_rows.append({
                        "partner": pname, "variant": vname, "anchor": aname,
                        "horizon": h, "beta": b, "val_qlike": v,
                        "test_qlike": t})
                    if best is None or v < best[0]:
                        best = (v, b, vname, F)
            v, b, vname, F = best
            label = f"{pname} + {aname}"
            register(label, h, ((1.0 - b) * F + b * A)[:, TEST], "two-way",
                     partner=pname, anchor=aname, beta=float(b),
                     variant=vname, val_qlike=v)
            half = (0.5 * F + 0.5 * A)[:, TEST]
            q_half = np.nanmean(qlike_batch(half, S_test, ld_test), 0)
            q_part = np.nanmean(qlike_batch(F[:, TEST], S_test, ld_test), 0)
            s = series[(label, h)]
            q_anc = series[(aname, h)]["qlike"]
            q_ew = series[("EWMA", h)]["qlike"]
            d_a = dm_test(s["qlike"], q_anc, h=h)
            d_p = dm_test(s["qlike"], q_part, h=h)
            d_e = dm_test(s["qlike"], q_ew, h=h)
            d_h = dm_test(q_half, q_anc, h=h)
            two_rows.append({
                "partner": pname, "variant": vname, "anchor": aname,
                "horizon": h, "n_seeds": F.shape[0], "beta": float(b),
                "val_qlike": v,
                "test_qlike": float(np.nanmean(s["qlike"])),
                "test_qlike_sd_seeds": (float(np.std(s["qlike_seed"], ddof=1))
                                        if F.shape[0] > 1 else np.nan),
                "partner_test_qlike": float(np.nanmean(q_part)),
                "anchor_test_qlike": float(np.nanmean(q_anc)),
                "dm_vs_anchor": d_a[0], "p_vs_anchor": d_a[1],
                "dm_vs_partner": d_p[0], "p_vs_partner": d_p[1],
                "dm_vs_ewma": d_e[0], "p_vs_ewma": d_e[1],
                "test_qlike_half": float(np.nanmean(q_half)),
                "dm_half_vs_anchor": d_h[0], "p_half_vs_anchor": d_h[1]})
            two_best[(pname, aname, h)] = (v, label)
        print(f"  two-way: {pname} + {aname} done "
              f"({time.time() - t_start:.0f}s)", flush=True)
    two = pd.DataFrame(two_rows)
    two.to_csv(out / "two_way.csv", index=False)
    pd.DataFrame(sweep_rows).to_csv(out / "two_way_sweep.csv", index=False)

    # ── three-way combinations ──────────────────────────────────────────
    tri_rows = []
    pairs = []
    for names in groups:
        if "NGF" in names:
            pairs += [(names["NGF"], names[m]) for m in ESTIMATED[1:]
                      if m in names]
    step = args.tri_step
    n_g = int(round(1.0 / step))
    grid = [(i * step, j * step, 1.0 - (i + j) * step)
            for i in range(n_g + 1) for j in range(n_g + 1 - i)]
    for (pa, pb), (aname, afc) in itertools.product(pairs, anchors.items()):
        for h in horizons:
            FA, FB, A = models[pa][h], models[pb][h], afc[h]
            if FA.shape[0] != FB.shape[0] and 1 not in (FA.shape[0],
                                                        FB.shape[0]):
                raise SystemExit(f"{pa} and {pb} have different seeds")
            best = None
            for wa, wb, wc in grid:
                Hw = wa * FA[:, VAL] + wb * FB[:, VAL] + wc * A[:, VAL]
                v = float(np.nanmean(qlike_batch(Hw, S_val, ld_val)))
                if best is None or v < best[0]:
                    best = (v, wa, wb, wc)
            v, wa, wb, wc = best
            label = f"{pa} + {pb} + {aname}"
            register(label, h,
                     wa * FA[:, TEST] + wb * FB[:, TEST] + wc * A[:, TEST],
                     "three-way", partner=f"{pa} + {pb}", anchor=aname,
                     val_qlike=v)
            s = series[(label, h)]
            row = {"model_a": pa, "model_b": pb, "anchor": aname,
                   "horizon": h, "w_a": wa, "w_b": wb, "w_anchor": wc,
                   "val_qlike": v,
                   "test_qlike": float(np.nanmean(s["qlike"]))}
            for tag, nm in (("a", pa), ("b", pb)):
                v2, l2 = two_best[(nm, aname, h)]
                d = dm_test(s["qlike"], series[(l2, h)]["qlike"], h=h)
                row.update({f"two_way_{tag}_val": v2,
                            f"two_way_{tag}_test": float(np.nanmean(
                                series[(l2, h)]["qlike"])),
                            f"dm_vs_two_way_{tag}": d[0],
                            f"p_vs_two_way_{tag}": d[1]})
            d = dm_test(s["qlike"], series[(aname, h)]["qlike"], h=h)
            row.update({"dm_vs_anchor": d[0], "p_vs_anchor": d[1]})
            tri_rows.append(row)
        print(f"  three-way: {pa} + {pb} + {aname} done "
              f"({time.time() - t_start:.0f}s)", flush=True)
    tri = pd.DataFrame(tri_rows)
    tri.to_csv(out / "three_way.csv", index=False)

    # ── every series: QLIKE, Frobenius, GMV, tests against the smoothers ─
    rows = []
    labels = list(dict.fromkeys(l for (l, _) in series))
    for label in labels:
        for h in horizons:
            s = series[(label, h)]
            row = {"series": label, "kind": s["kind"], "horizon": h,
                   "n_seeds": s["n_seeds"],
                   "qlike": float(np.nanmean(s["qlike"])),
                   "frobenius": float(np.nanmean(s["frob"])),
                   "gmv_var_ann": float(np.nanmean(s["gmv_var"]) * bpy),
                   "gmv_turnover": s["turnover"]}
            for ref in ("EWMA", "diurnal EWMA"):
                key = ref.replace(" ", "_").lower()
                r = series[(ref, h)]
                if label == ref:
                    continue
                for stat, col in (("qlike", "dm_qlike"), ("frob", "dm_frob"),
                                  ("gmv_var", "ec")):
                    d = dm_test(s[stat], r[stat], h=h)
                    row[f"{col}_vs_{key}"] = d[0]
                    row[f"p_{col}_vs_{key}"] = d[1]
            rows.append(row)
    ser = pd.DataFrame(rows)
    ser.to_csv(out / "series.csv", index=False)
    for h in horizons:
        df = pd.DataFrame({l: series[(l, h)]["qlike"] for l in labels})
        df.insert(0, "t", test_idx)
        df.to_csv(out / f"losses_h{h}.csv", index=False)

    # ── pairwise Diebold-Mariano ────────────────────────────────────────
    pair_rows = []
    for h in horizons:
        for a, b in itertools.combinations(labels, 2):
            d = dm_test(series[(a, h)]["qlike"], series[(b, h)]["qlike"], h=h)
            pair_rows.append({"horizon": h, "a": a, "b": b,
                              "qlike_a": float(np.nanmean(series[(a, h)]["qlike"])),
                              "qlike_b": float(np.nanmean(series[(b, h)]["qlike"])),
                              "dm": d[0], "p": d[1]})
    pd.DataFrame(pair_rows).to_csv(out / "dm_pairs.csv", index=False)

    # ── model confidence sets ───────────────────────────────────────────
    mcs_rows = []
    n_test = len(test_idx)
    edges = np.linspace(0, n_test, cfg["n_subperiods"] + 1).astype(int)
    windows = [("full", slice(0, n_test))] + [
        (f"SP{i + 1}", slice(edges[i], edges[i + 1]))
        for i in range(cfg["n_subperiods"])]
    designs = {
        "individual": [l for l in labels
                       if series[(l, horizons[0])]["kind"]
                       in ("model", "anchor", "reference")],
        "with combinations": labels}
    for (dname, members), h, (wname, sl) in itertools.product(
            designs.items(), horizons, windows):
        surv, pv = mcs({l: series[(l, h)]["qlike"][sl] for l in members},
                       cfg["mcs_alpha"], cfg["mcs_bootstrap"],
                       cfg["mcs_block_len"])
        for l in members:
            mcs_rows.append({
                "design": dname, "horizon": h, "window": wname,
                "series": l, "kind": series[(l, h)]["kind"],
                "qlike": float(np.nanmean(series[(l, h)]["qlike"][sl])),
                "mcs_p": pv.get(l, np.nan), "in_mcs": l in surv})
    print(f"  model confidence sets done ({time.time() - t_start:.0f}s)",
          flush=True)
    pd.DataFrame(mcs_rows).to_csv(out / "mcs.csv", index=False)

    # ── digest ──────────────────────────────────────────────────────────
    pd.set_option("display.width", 200)
    summary = {"run": str(run), "test_blocks": int(len(test_idx)),
               "integrity_max_abs_diff": max(integrity.values(), default=None),
               "diurnal_lambda": {str(h): dinfo["lambda"][h] for h in horizons},
               "headline": {}}
    for h in horizons:
        sub = ser[ser.horizon == h].sort_values("qlike")
        show = sub[["series", "kind", "qlike", "dm_qlike_vs_diurnal_ewma",
                    "p_dm_qlike_vs_diurnal_ewma", "gmv_var_ann"]].head(15).copy()
        show["series"] = show["series"].map(display)
        print(f"\nh={h}: fifteen lowest test QLIKE\n"
              f"{show.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
        t2 = two[(two.horizon == h) & two.partner.isin(estimated)]
        print(f"\nh={h}: estimated partners\n" + t2[[
            "partner", "anchor", "beta", "test_qlike", "partner_test_qlike",
            "anchor_test_qlike", "dm_vs_anchor", "dm_vs_partner"]].to_string(
                index=False, float_format=lambda x: f"{x:.3f}"))
        summary["headline"][str(h)] = {
            "best_series": sub.iloc[0]["series"],
            "best_qlike": float(sub.iloc[0]["qlike"]),
            "ewma": float(ser[(ser.series == "EWMA")
                              & (ser.horizon == h)]["qlike"].iloc[0]),
            "diurnal_ewma": float(ser[(ser.series == "diurnal EWMA")
                                      & (ser.horizon == h)]["qlike"].iloc[0])}
    if len(tri):
        print("\nthree-way\n" + tri[[
            "model_a", "model_b", "anchor", "horizon", "w_a", "w_b",
            "w_anchor", "test_qlike", "two_way_a_test", "two_way_b_test",
            "dm_vs_two_way_a", "dm_vs_two_way_b"]].to_string(
                index=False, float_format=lambda x: f"{x:.3f}"))
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n-> {out}  ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()
