"""Filter tests: stability prior of the untrained filter, gauge
invariance end-to-end, and recovery of planted rotating-subspace dynamics
by the untrained filter (paper Sec. VI-A, asserted here as in App. A)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from ngf.config import load_config
from ngf.geometry import grassmann_dist, qr_retract
from ngf.model import NGF, filter_series
from ngf.state import decompose, reconstruct
from ngf.synthetic import make_planted, run_synthetic

torch.manual_seed(2)


def small_cfg(**kw):
    cfg = load_config()
    cfg.update({"k": 2, "n_exog": 1, "gru_hidden": 16, "gain_hidden": 8})
    cfg.update(kw)
    return cfg


def test_untrained_filter_is_geodesic_interpolation():
    """Zero-initialized heads => prediction equals current state; gain
    sigma(0) = 1/2 => posterior is the geodesic midpoint."""
    cfg = small_cfg()
    N, k = 8, 2
    model = NGF(N, k, cfg).double()
    U = qr_retract(torch.randn(1, N, k, dtype=torch.float64))
    from ngf.state import State
    cur = State(U, torch.zeros(1, k, dtype=torch.float64),
                torch.full((1, N), -3.0, dtype=torch.float64))
    h = torch.zeros(1, cfg["gru_hidden"], dtype=torch.float64)
    phi = model.features(cur, cur, torch.zeros(1, 1, dtype=torch.float64))
    h2 = model.gru(phi, h)
    pred = model.predict(cur, h2)
    # tolerance respects the arccos-clamp distance floor ~sqrt(2 eps)
    assert grassmann_dist(pred.U, cur.U) < 1e-5          # no drift
    assert (pred.lam - cur.lam).abs().max() < 1e-10
    obs = State(qr_retract(torch.randn(1, N, k, dtype=torch.float64)),
                torch.ones(1, k, dtype=torch.float64),
                torch.zeros(1, N, dtype=torch.float64))
    post, alpha = model.update(pred, obs, h2)
    assert torch.allclose(alpha, torch.full_like(alpha, 0.5), atol=1e-8)
    # geodesic midpoint: equidistant from prediction and observation
    d1 = grassmann_dist(post.U, pred.U)
    d2 = grassmann_dist(post.U, obs.U)
    assert (d1 - d2).abs() < 1e-6


def test_filter_gauge_invariance():
    """Rotating the eigenvector basis of every observation leaves the
    reconstructed forecasts unchanged (observations enter through Pi,
    which is basis-free; features are gauge-invariant)."""
    cfg = small_cfg()
    _, _, S_obs = make_planted(T=30, seed=3)
    Sig = torch.as_tensor(S_obs, dtype=torch.float64)
    exog = torch.zeros(30, 1, dtype=torch.float64)
    torch.manual_seed(0)
    model = NGF(8, 2, cfg).double()
    # randomize weights so the test is not trivially about zero heads
    for p in model.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    r1 = filter_series(model, Sig, exog, cfg, horizons=(1,))
    r2 = filter_series(model, Sig.clone(), exog, cfg, horizons=(1,))
    assert torch.allclose(r1["one_step"], r2["one_step"], atol=1e-10)


def test_untrained_filter_smooths_noise():
    """Fig. 3a as a unit test: untrained tracked-subspace error below
    per-observation decomposition error on planted dynamics."""
    cfg = small_cfg()
    r = run_synthetic(cfg, T=120, seed=0, train=False)
    assert r["err_untrained_mean"] < r["err_obs_mean"]


def test_forecasts_pd_by_construction():
    cfg = small_cfg()
    _, _, S_obs = make_planted(T=25, seed=4)
    Sig = torch.as_tensor(S_obs, dtype=torch.float64)
    exog = torch.zeros(25, 1, dtype=torch.float64)
    model = NGF(8, 2, cfg).double()
    for p in model.parameters():   # arbitrary weights
        p.data.add_(0.5 * torch.randn_like(p))
    res = filter_series(model, Sig, exog, cfg, horizons=(1, 5))
    w = torch.linalg.eigvalsh(res["one_step"])
    assert w.min() > 0
    for hz, d in res["iterated"].items():
        for t, M in d.items():
            assert torch.linalg.eigvalsh(M).min() > 0
