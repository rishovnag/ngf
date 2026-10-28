#!/usr/bin/env python3
"""Representation-floor diagnostic (paper Sec. VI-E, Eq. (floor)).

For each test-region block, computes the QLIKE of the *oracle state*:

    F_k = mean_t  L( Sigma(Pi_k(Sigma_obs_t)),  Sigma_obs_t ),

the best loss the rank-k-plus-diagonal family can attain given perfect
foresight of the contemporaneous observation. Uses the exact observation
map Pi (ngf.state.decompose) and reconstruction (ngf.state.reconstruct)
of the model — no reimplementation — so the floor is the floor of the
family the filter actually lives in.

Interpretation contract (fixed in the manuscript before this was run):
  - F_k near NGF's test QLIKE  => the state family is the binding
    constraint (capacity tax); EWMA wins because it forecasts in the
    full SPD cone.
  - F_k near zero              => the compression is nearly free; the
    residual EWMA gap is genuinely dynamic (transition + gain).

Outputs results/diagnostics/repr_floor.csv with the floor per estimator,
per k, per region (full test, chronological sub-periods, calm/stress
realized-variance split), plus reference mean QLIKEs of NGF and EWMA
read from the results store when available.

Usage:
    python scripts/compute_repr_floor.py [--tag main_v2]
        [--estimators subsampled kernel] [--k-range 1 6]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.config import load_config
from ngf.data import load_store
from ngf.state import decompose, qlike, reconstruct
from ngf.train import splits

DTYPE = torch.float64


def floor_series(Sig: torch.Tensor, k: int, cfg: dict) -> np.ndarray:
    """Per-block oracle-state QLIKE for the full series (batched)."""
    out = np.empty(len(Sig))
    B = 512
    for lo in range(0, len(Sig), B):
        chunk = Sig[lo: lo + B]
        s = decompose(chunk, k, cfg["eig_floor"], cfg["resid_floor"])
        H = reconstruct(s)
        out[lo: lo + B] = qlike(H, chunk).numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="YAML config override (e.g. configs/panel_b.yaml)")
    ap.add_argument("--tag", default="main_v2",
                    help="results tag used only for the NGF/EWMA reference "
                         "rows; the floor itself needs no trained model")
    ap.add_argument("--estimators", nargs="*",
                    default=["subsampled", "kernel"])
    ap.add_argument("--k-range", type=int, nargs=2, default=[1, 6])
    args = ap.parse_args()
    cfg = load_config(args.config)
    store = load_store(cfg["rcov_store"])
    out_dir = Path(cfg["results_dir"]) / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for est in args.estimators:
        Sig_np = store[est]
        T = len(Sig_np)
        tr_end, va_end = splits(T, cfg)
        test_idx = np.arange(va_end, T)
        Sig = torch.as_tensor(Sig_np, dtype=DTYPE)
        # calm/stress split by realized variance (trace), within test
        tr_test = np.trace(Sig_np[test_idx], axis1=1, axis2=2)
        stress = tr_test >= np.quantile(tr_test, 0.9)
        sub_edges = np.linspace(0, len(test_idx),
                                cfg["n_subperiods"] + 1).astype(int)
        for k in range(args.k_range[0], args.k_range[1] + 1):
            fl = floor_series(Sig, k, cfg)[test_idx]
            regions = {"test": np.ones(len(test_idx), dtype=bool),
                       "calm": ~stress, "stress": stress}
            for sp in range(cfg["n_subperiods"]):
                m = np.zeros(len(test_idx), dtype=bool)
                m[sub_edges[sp]: sub_edges[sp + 1]] = True
                regions[f"subperiod_{sp + 1}"] = m
            for name, m in regions.items():
                vals = fl[m]
                vals = vals[np.isfinite(vals)]
                rows.append({"estimator": est, "k": k, "region": name,
                             "floor_qlike": float(np.mean(vals)),
                             "n_blocks": int(len(vals))})
            print(f"[{est}] k={k}: F_k(test) = "
                  f"{rows[-len(regions)]['floor_qlike']:.4f}")

        # ── Compressed-EWMA diagnostic ───────────────────────────────────
        # The sharpest reading of the floor: apply Pi_k to the *winning
        # forecaster's own forecasts*. If Pi_k(EWMA) still beats NGF, the
        # family demonstrably admits a forecaster better than NGF, and the
        # EWMA gap is dynamic, not representational.
        from ngf.baselines import ewma_forecast
        from ngf.evaluation import dm_test
        ew = ewma_forecast(Sig_np, cfg["ewma_lambda"], (1, 5))
        for h in (1, 5):
            fc = ew[h]
            valid = np.array([t for t in test_idx
                              if not np.any(np.isnan(fc[t]))])
            H = torch.as_tensor(fc[valid], dtype=DTYPE)
            S = Sig[valid]
            q_plain = qlike(H, S).numpy()
            rows.append({"estimator": est, "k": -1,
                         "region": f"EWMA_h{h}_test",
                         "floor_qlike": float(np.mean(q_plain)),
                         "n_blocks": int(len(valid))})
            # per-block NGF reference series for a DM test against the
            # compressed-EWMA frontier (is NGF at its family's frontier?)
            q_ngf = None
            f_ngf = Path(cfg["results_dir"]) / args.tag / f"qlike_NGF_h{h}.csv"
            if f_ngf.exists() and est == cfg["rcov_estimator"]:
                ngf_df = pd.read_csv(f_ngf)
                lut = dict(zip(ngf_df["t"].values, ngf_df["qlike"].values))
                q_ngf = np.array([lut.get(t, np.nan) for t in valid])
            for k in range(args.k_range[0], args.k_range[1] + 1):
                s = decompose(H, k, cfg["eig_floor"], cfg["resid_floor"])
                q_comp = qlike(reconstruct(s), S).numpy()
                row = {"estimator": est, "k": k,
                       "region": f"EWMA_h{h}_compressed",
                       "floor_qlike": float(np.mean(q_comp)),
                       "n_blocks": int(len(valid))}
                if q_ngf is not None:
                    stat, p, _ = dm_test(q_ngf, q_comp, h=h)
                    row["dm_vs_ngf_stat"] = stat     # negative favors NGF
                    row["dm_vs_ngf_p"] = p
                rows.append(row)
                print(f"[{est}] h={h} k={k}: QLIKE(Pi_k(EWMA)) = "
                      f"{np.mean(q_comp):.4f}  (EWMA {np.mean(q_plain):.4f}"
                      + (f"; DM vs NGF {row['dm_vs_ngf_stat']:+.2f}, "
                         f"p={row['dm_vs_ngf_p']:.3f}" if q_ngf is not None
                         else "") + ")")

        # reference rows: NGF mean test QLIKE from the results store,
        # when the tag has been run on this estimator's target
        res_dir = Path(cfg["results_dir"]) / args.tag
        for model in ("NGF", "EWMA"):
            f = res_dir / f"qlike_{model}_h1.csv"
            if f.exists() and est == cfg["rcov_estimator"]:
                q = pd.read_csv(f)["qlike"]
                rows.append({"estimator": est, "k": -1,
                             "region": f"reference_{model}_h1",
                             "floor_qlike": float(np.nanmean(q)),
                             "n_blocks": int(q.notna().sum())})
        # conditional win rate of NGF vs EWMA by realized-variance decile
        # (backs the calm/stress sentence in Sec. VI-E)
        f_n = res_dir / "qlike_NGF_h1.csv"
        f_e = res_dir / "qlike_EWMA_h1.csv"
        if f_n.exists() and f_e.exists() and est == cfg["rcov_estimator"]:
            qn = pd.read_csv(f_n)["qlike"].values
            qe = pd.read_csv(f_e)["qlike"].values
            m = np.isfinite(qn) & np.isfinite(qe)
            win = (qn < qe)
            for name, mask in [("stress", stress & m), ("calm", ~stress & m)]:
                wr = float(win[mask].mean())
                rows.append({"estimator": est, "k": -1,
                             "region": f"ngf_winrate_vs_ewma_{name}",
                             "floor_qlike": wr,
                             "n_blocks": int(mask.sum())})
                print(f"[{est}] NGF win rate vs EWMA ({name}): {wr:.3f} "
                      f"({mask.sum()} blocks)")

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "repr_floor.csv", index=False)
    print(f"\n-> {out_dir / 'repr_floor.csv'}")
    # headline verdict for the paper paragraph
    for est in args.estimators:
        sub = df[(df.estimator == est) & (df.region == "test") & (df.k > 0)]
        if len(sub):
            print(f"\n[{est}] representation floor by k (test region):")
            print(sub[["k", "floor_qlike"]].to_string(index=False))


if __name__ == "__main__":
    main()
