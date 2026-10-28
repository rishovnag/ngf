#!/usr/bin/env python3
"""Measured computational cost (paper Sec. VI, computational cost):
wall-clock per filtered block for NGF, GROUSE, PETRELS, and the
observation eigendecomposition, at the panel size (N = 15, from the
real store when present) and on synthetic SPD sequences at
N = 30, 60, 120 (k = 3 throughout). Writes
results/diagnostics/complexity.csv; table emitted by make_tables.py.

Usage: python scripts/benchmark_complexity.py [--reps 200]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from ngf.baselines import _tracker_run
from ngf.config import load_config
from ngf.model import NGF, filter_series
from ngf.state import decompose


def synth_spd(T, N, seed=0):
    rng = np.random.RandomState(seed)
    S = []
    for _ in range(T):
        X = rng.randn(N, 4 * N)
        S.append(X @ X.T / (4 * N) + 0.05 * np.eye(N))
    return np.stack(S)


def bench_ngf(Sig_np, cfg, reps):
    T, N, _ = Sig_np.shape
    model = NGF(N, cfg["k"], cfg).double()
    Sig = torch.as_tensor(Sig_np, dtype=torch.float64)
    exog = torch.zeros(T, cfg["n_exog"], dtype=torch.float64)
    with torch.no_grad():                      # warm-up + timing
        filter_series(model, Sig[:20], exog[:20], cfg, horizons=(1,))
        t0 = time.perf_counter()
        filter_series(model, Sig, exog, cfg, horizons=(1,))
        dt = time.perf_counter() - t0
    return 1000.0 * dt / T


def bench_tracker(Sig_np, method, param, reps):
    T = len(Sig_np)
    _tracker_run(Sig_np[:20], 3, method, param, 0.94, (1,))
    t0 = time.perf_counter()
    _tracker_run(Sig_np, 3, method, param, 0.94, (1,))
    return 1000.0 * (time.perf_counter() - t0) / T


def bench_spdsru(Sig_np, cfg):
    from ngf.baselines import SPDSRU
    T, N, _ = Sig_np.shape
    net = SPDSRU(N, cfg.get("spdsru_channels", 8),
                 cfg.get("spdsru_scales", 4)).double()
    Sig = torch.as_tensor(Sig_np, dtype=torch.float64)
    with torch.no_grad():
        M = net.init_state(Sig[0:1])
        for t in range(20):                    # warm-up
            M, _ = net.step(M, Sig[t: t + 1])
        t0 = time.perf_counter()
        for t in range(T - 1):
            M, _ = net.step(M, Sig[t: t + 1])
        dt = time.perf_counter() - t0
    return 1000.0 * dt / (T - 1)


def bench_eigh(Sig_np):
    Sig = torch.as_tensor(Sig_np, dtype=torch.float64)
    decompose(Sig[:20], 3)
    t0 = time.perf_counter()
    decompose(Sig, 3)
    return 1000.0 * (time.perf_counter() - t0) / len(Sig_np)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200,
                    help="synthetic sequence length per N")
    args = ap.parse_args()
    cfg = load_config()
    out = Path(cfg["results_dir"]) / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    panels = {}
    store_path = Path(cfg["rcov_store"])
    if store_path.exists():
        from ngf.data import load_store
        Sig = load_store(str(store_path))[cfg["rcov_estimator"]]
        panels[Sig.shape[-1]] = Sig[: max(args.reps, 200)]
    for N in (30, 60, 120):
        panels[N] = synth_spd(args.reps, N)
    if 15 not in panels:
        panels[15] = synth_spd(args.reps, 15)
    for N in sorted(panels):
        S = panels[N]
        rows.append({"model": "NGF filter step", "N": N,
                     "ms_per_block": bench_ngf(S, cfg, args.reps)})
        rows.append({"model": "GROUSE step", "N": N,
                     "ms_per_block": bench_tracker(S, "grouse", 300.0,
                                                   args.reps)})
        rows.append({"model": "PETRELS step", "N": N,
                     "ms_per_block": bench_tracker(S, "petrels", 0.995,
                                                   args.reps)})
        rows.append({"model": "SPD-SRU step", "N": N,
                     "ms_per_block": bench_spdsru(S, cfg)})
        rows.append({"model": "Observation eigendecomposition", "N": N,
                     "ms_per_block": bench_eigh(S)})
        print(f"N={N}: " + ", ".join(
            f"{r['model']} {r['ms_per_block']:.2f}ms"
            for r in rows[-4:]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "complexity.csv", index=False)
    print(f"-> {out / 'complexity.csv'}")


if __name__ == "__main__":
    main()
