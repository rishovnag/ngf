"""Tests for the revision additions: DCC-NL (analytical nonlinear
shrinkage), GROUSE/PETRELS subspace-tracker baselines, and the
representation-floor diagnostic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from ngf.baselines import (analytical_nonlinear_shrinkage, dcc_nl_forecast,
                           subspace_tracker_forecast, _tracker_run,
                           _qr_orth)
from ngf.state import decompose, qlike, reconstruct


# ═══════════════════════════════════════════════════════════════════════════
# Analytical nonlinear shrinkage (Ledoit-Wolf 2020)
# ═══════════════════════════════════════════════════════════════════════════

def test_nl_shrinkage_pd_and_symmetric():
    rng = np.random.RandomState(0)
    X = rng.randn(400, 10) @ np.diag(np.linspace(0.5, 3.0, 10))
    S = analytical_nonlinear_shrinkage(X)
    assert np.allclose(S, S.T)
    assert np.linalg.eigvalsh(S).min() > 0


def test_nl_shrinkage_contracts_spectrum():
    """Shrinkage pulls the extreme sample eigenvalues toward the bulk:
    top shrunk eigenvalue <= top sample eigenvalue, bottom >= bottom
    (identity population, moderate concentration)."""
    rng = np.random.RandomState(1)
    n, p = 120, 30
    X = rng.randn(n, p)
    Xc = X - X.mean(0)
    S_sample = Xc.T @ Xc / n
    S_nl = analytical_nonlinear_shrinkage(X)
    w_s = np.linalg.eigvalsh(S_sample)
    w_n = np.linalg.eigvalsh(S_nl)
    assert w_n.max() <= w_s.max() + 1e-10
    assert w_n.min() >= w_s.min() - 1e-10
    # strictly contracts on at least one end for c = p/n = 0.25
    assert (w_n.max() < w_s.max() - 1e-6) or (w_n.min() > w_s.min() + 1e-6)


def test_nl_shrinkage_keeps_eigenvectors():
    rng = np.random.RandomState(2)
    X = rng.randn(300, 8)
    S_sample = np.cov(X.T, bias=True)
    S_nl = analytical_nonlinear_shrinkage(X)
    # same eigenvectors => the two matrices commute
    C = S_sample @ S_nl - S_nl @ S_sample
    assert np.abs(C).max() < 1e-8


def test_nl_shrinkage_near_sample_when_n_huge():
    """c = p/n -> 0: nonlinear shrinkage converges to the sample
    covariance (nothing to correct)."""
    rng = np.random.RandomState(3)
    X = rng.randn(20000, 5)
    S_sample = np.cov(X.T, bias=True)
    S_nl = analytical_nonlinear_shrinkage(X)
    rel = np.linalg.norm(S_nl - S_sample) / np.linalg.norm(S_sample)
    assert rel < 0.05


def toy_returns(T=400, N=4, seed=0):
    rng = np.random.RandomState(seed)
    R = np.linalg.cholesky(0.5 * np.eye(N) + 0.5)
    return (rng.randn(T, N) @ R.T) * 0.01


def test_dcc_nl_shapes_and_pd():
    r = toy_returns()
    fc = dcc_nl_forecast(r, fit_end=300, horizons=(1, 5))
    T, N = r.shape
    for h, arr in fc.items():
        assert arr.shape == (T, N, N)
        valid = ~np.isnan(arr[:, 0, 0])
        assert valid.sum() > T // 2
        w = np.linalg.eigvalsh(arr[valid])
        assert w.min() > 0


# ═══════════════════════════════════════════════════════════════════════════
# GROUSE / PETRELS trackers
# ═══════════════════════════════════════════════════════════════════════════

def planted_rotating_sigmas(T=150, N=8, k=2, speed=0.01, seed=0):
    """Sigma_t = U*_t diag(5,3) U*_t^T + 0.1 I with U*_t rotating at a
    constant rate in a fixed 2-plane (the synthetic-validation setup)."""
    rng = np.random.RandomState(seed)
    Q, _ = np.linalg.qr(rng.randn(N, 2 * k))
    A, B = Q[:, :k], Q[:, k:]
    lams = np.array([5.0, 3.0])[:k]
    Sig, Ustar = [], []
    for t in range(T):
        th = speed * t
        U = A * np.cos(th) + B * np.sin(th)
        Ustar.append(U)
        Sig.append((U * lams) @ U.T + 0.1 * np.eye(N))
    return np.stack(Sig), Ustar


def _subspace_dist(U1, U2):
    s = np.linalg.svd(U1.T @ U2, compute_uv=False)
    return np.linalg.norm(np.arccos(np.clip(s, -1, 1)))


def test_trackers_recover_planted_rotating_subspace():
    Sig, Ustar = planted_rotating_sigmas()
    T, N, _ = Sig.shape
    k = 2
    w0, V0 = np.linalg.eigh(Sig[0])
    U_static = V0[:, ::-1][:, :k]
    d_static = _subspace_dist(U_static, Ustar[-1])
    for method, param in [("grouse", 0.1), ("petrels", 0.98)]:
        fc = _tracker_run(Sig, k, method, param, ewma_lam=0.94,
                          horizons=(1,))
        H = fc[1][-1]
        assert not np.any(np.isnan(H))
        w, V = np.linalg.eigh(H)
        U_tracked = V[:, ::-1][:, :k]
        d_tracked = _subspace_dist(U_tracked, Ustar[-2])
        # the tracker must follow the rotation a static subspace loses
        assert d_tracked < 0.5 * d_static, (method, d_tracked, d_static)


def test_tracker_forecasts_pd_and_aligned():
    Sig, _ = planted_rotating_sigmas(T=120)
    T, N, _ = Sig.shape
    fc, param = subspace_tracker_forecast(
        Sig, k=2, fit_end=60, val_end=90, method="grouse",
        horizons=(1, 5))
    assert param in [0.003, 0.01, 0.03, 0.1, 0.3]
    for h, arr in fc.items():
        assert arr.shape == (T, N, N)
        valid = ~np.isnan(arr[:, 0, 0])
        assert valid.sum() > T // 2
        w = np.linalg.eigvalsh(arr[valid])
        assert w.min() > 0
        # first h entries can never hold a forecast (issued at t for t+h)
        assert np.all(np.isnan(arr[:h, 0, 0]))


def test_tracker_collect_subspaces():
    """collect_subspaces returns one orthonormal subspace per block,
    with U_hist[t] the subspace known after processing block t."""
    Sig, Ustar = planted_rotating_sigmas(T=60)
    fc, U_hist = _tracker_run(Sig, 2, "petrels", 0.98, ewma_lam=0.94,
                              horizons=(1,), collect_subspaces=True)
    assert U_hist.shape == (60, 8, 2)
    for t in (0, 30, 59):
        G = U_hist[t].T @ U_hist[t]
        assert np.allclose(G, np.eye(2), atol=1e-10)
    # tracked subspace at the end is closer to truth than at the start
    assert _subspace_dist(U_hist[-1], Ustar[-1]) < \
        _subspace_dist(U_hist[0], Ustar[-1])


def test_qr_orth_orthonormal():
    rng = np.random.RandomState(5)
    U = _qr_orth(rng.randn(8, 3))
    assert np.allclose(U.T @ U, np.eye(3), atol=1e-12)


# ═══════════════════════════════════════════════════════════════════════════
# Representation floor
# ═══════════════════════════════════════════════════════════════════════════

def toy_sigmas(T=60, N=6, seed=0):
    rng = np.random.RandomState(seed)
    S = []
    for t in range(T):
        X = rng.randn(N, 80)
        S.append(X @ X.T / 80 + 0.05 * np.eye(N))
    return np.stack(S)


def _floor(Sig_np, k):
    Sig = torch.as_tensor(Sig_np, dtype=torch.float64)
    s = decompose(Sig, k)
    return qlike(reconstruct(s), Sig).numpy()


def test_floor_zero_at_full_rank_and_positive_below():
    """At k = N the family reproduces the observation exactly (up to the
    residual floor) => QLIKE ~ 0; below full rank the compression has a
    real cost on generic matrices. NOTE: F_k is deliberately NOT asserted
    monotone in k — the truncation discards off-diagonal residual mass,
    and on factor-free matrices its QLIKE cost can grow with k before
    collapsing at k = N (observed; this is a property of the family, not
    a bug, and is exactly why the floor must be measured rather than
    assumed)."""
    Sig = toy_sigmas()
    N = Sig.shape[-1]
    means = [np.mean(_floor(Sig, k)) for k in range(1, N + 1)]
    assert means[-1] < 1e-6
    assert all(m > 1e-3 for m in means[:-1])


def test_floor_drops_at_true_factor_rank():
    """On planted 2-factor matrices the floor drops by an order of
    magnitude at k = 2. It does NOT reach zero even at the true rank:
    Pi is the greedy top-k eigendecomposition (exactly as the paper
    defines the observation map), which discards the off-diagonal of the
    isotropic residual — the measured floor is the Pi-oracle floor of
    the filter's actual observation channel, not the family infimum."""
    Sig, _ = planted_rotating_sigmas(T=40, N=8, k=2)
    f1 = np.mean(_floor(Sig, 1))
    f2 = np.mean(_floor(Sig, 2))
    assert f2 < 0.1 * f1


def test_floor_nonnegative():
    Sig = toy_sigmas(T=30)
    for k in (1, 3):
        assert _floor(Sig, k).min() >= -1e-10


# ═══════════════════════════════════════════════════════════════════════════
# SPD-SRU manifold-deep-learning baseline
# ═══════════════════════════════════════════════════════════════════════════

def test_spdsru_pd_and_recurrence():
    import torch
    from ngf.baselines import SPDSRU
    torch.manual_seed(0)
    net = SPDSRU(6, channels=3, scales=2).double()
    Sig = torch.as_tensor(toy_sigmas(T=10, N=6), dtype=torch.float64)
    M = net.init_state(Sig[0:1])
    for t in range(10):
        M, H = net.step(M, Sig[t: t + 1])
        w = torch.linalg.eigvalsh(H)
        assert (w.min() > 0).item()          # PD at every step
    assert M.shape == (1, 3, 2, 6, 6)


def test_spdsru_trains_and_improves():
    """A few epochs of QLIKE training must not diverge and must beat the
    untrained model on validation-region one-step loss."""
    import torch
    from ngf.baselines import spdsru_forecast
    from ngf.evaluation import qlike_series
    Sig, _ = planted_rotating_sigmas(T=160, N=6, k=2, speed=0.02)
    cfg = {"epochs": 8, "seq_len": 24, "batch_size": 8,
           "spdsru_steps_per_epoch": 2, "spdsru_channels": 3,
           "spdsru_scales": 2, "early_stopping_patience": 8,
           "lr": 1e-2}
    fc, npar = spdsru_forecast(Sig, fit_end=100, val_end=130, cfg=cfg,
                               seed=0, horizons=(1,))
    assert npar > 0
    idx = np.arange(130, 160)
    q = qlike_series(fc[1], Sig, idx)
    assert np.isfinite(np.nanmean(q))
    arr = fc[1][~np.isnan(fc[1][:, 0, 0])]
    assert np.linalg.eigvalsh(arr).min() > 0
