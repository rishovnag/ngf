"""Inference and baseline sanity tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ngf.baselines import (ewma_forecast, geodesic_rw_forecast,
                           har_drd_forecast, ledoit_wolf_forecast,
                           match_hidden_size)
from ngf.config import load_config
from ngf.evaluation import dm_test, mcs, cusum_alarms, detection_metrics


def toy_sigmas(T=200, N=4, seed=0):
    rng = np.random.RandomState(seed)
    S = []
    base = np.eye(N)
    for t in range(T):
        X = rng.randn(N, 60) * (1 + 0.3 * np.sin(t / 20))
        S.append(X @ X.T / 60 + 0.05 * base)
    return np.stack(S)


def test_dm_null_calibration():
    rng = np.random.RandomState(0)
    stats = []
    for i in range(50):
        a = rng.randn(300) + 1.0
        b = a + rng.randn(300) * 0.5   # same mean loss
        s, p, _ = dm_test(a, b)
        stats.append(s)
    assert abs(np.mean(stats)) < 0.5


def test_dm_detects_difference():
    rng = np.random.RandomState(1)
    a = rng.randn(400) + 1.0
    b = rng.randn(400) + 1.5
    s, p, _ = dm_test(a, b)
    assert s < 0 and p < 0.01


def test_mcs_keeps_equals_drops_bad():
    rng = np.random.RandomState(2)
    base = rng.randn(400) + 1.0
    losses = {
        "good1": base + 0.1 * rng.randn(400),
        "good2": base + 0.1 * rng.randn(400),
        "bad": base + 1.0 + 0.1 * rng.randn(400),
    }
    surv, pvals = mcs(losses, alpha=0.10, n_boot=200, block_len=10)
    assert "bad" not in surv
    assert "good1" in surv or "good2" in surv


def test_baseline_shapes_and_pd():
    S = toy_sigmas()
    T, N, _ = S.shape
    for fc in (ewma_forecast(S), ledoit_wolf_forecast(S, window=50),
               har_drd_forecast(S, fit_end=150),
               geodesic_rw_forecast(S, k=2)):
        for h, arr in fc.items():
            assert arr.shape == (T, N, N)
            valid = ~np.isnan(arr[:, 0, 0])
            assert valid.sum() > T // 2
            w = np.linalg.eigvalsh(arr[valid])
            assert w.min() > -1e-10


def test_vech_gru_parameter_matching():
    cfg = load_config()
    N, k = 15, 3
    h = match_hidden_size(N, k, cfg)
    from ngf.baselines import VechGRU
    from ngf.model import NGF
    n_ngf = sum(p.numel() for p in NGF(N, k, cfg).parameters())
    n_gru = sum(p.numel() for p in VechGRU(N, h).parameters())
    assert abs(n_gru - n_ngf) / n_ngf < 0.10


def test_cusum_detects_level_shift():
    rng = np.random.RandomState(3)
    v = np.abs(rng.randn(300)) * 0.1
    v[200:210] += 3.0
    alarms = cusum_alarms(v, kappa=0.5, hthr=8.0)
    labels = np.zeros(300, dtype=bool)
    labels[200:210] = True
    met = detection_metrics(alarms, labels)
    assert met["detection_rate"] > 0
    assert met["false_alarms_per_1k"] < 50
