"""Anchor recursion: EWMA equivalence, PD, gradient flow."""
import numpy as np
import torch

from ngf.baselines import ewma_forecast

from ngf2.anchors import ConeAnchor
from ngf2.config import load_config

DTYPE = torch.float64


def _series(T=40, N=6, seed=3):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(T, N, N, generator=g, dtype=DTYPE)
    return X @ X.transpose(-2, -1) / N + 0.3 * torch.eye(N, dtype=DTYPE)


def test_linear_anchor_equals_riskmetrics_ewma():
    lam = 0.94
    cfg = load_config(anchor_space="linear", anchor_gamma_init=1 - lam,
                      anchor_gamma_learnable=False)
    anchor = ConeAnchor(cfg)
    Sig = _series()
    ew = ewma_forecast(Sig.numpy(), lam, (1,))
    A = anchor.init_state(Sig[0])
    for t in range(Sig.shape[0] - 1):
        if t >= 1:
            A = anchor.step(A, Sig[t])
        # after seeing block t, ewma_forecast's S forecasts block t+1
        if t >= 1:
            ref = ew[1][t + 1]
            err = np.abs(anchor.reconstruct(A).numpy() - ref).max()
            assert err < 1e-12, f"t={t}: {err}"


def test_log_anchor_pd_and_shapes(spd_batch):
    cfg = load_config(anchor_space="log")
    anchor = ConeAnchor(cfg)
    A = anchor.init_state(spd_batch)
    A = anchor.step(A, spd_batch)
    R = anchor.reconstruct(A)
    ev = torch.linalg.eigvalsh(R)
    assert (ev > 0).all()
    assert R.shape == spd_batch.shape


def test_gamma_learnable_gradient(spd_batch):
    cfg = load_config(anchor_space="linear", anchor_gamma_learnable=True)
    anchor = ConeAnchor(cfg)
    A = anchor.init_state(spd_batch)
    A = anchor.step(A, 2.0 * spd_batch)
    loss = anchor.reconstruct(A).sum()
    loss.backward()
    assert anchor.gamma_logit.grad is not None
    assert torch.isfinite(anchor.gamma_logit.grad)


def test_gamma_frozen_when_not_learnable():
    cfg = load_config(anchor_gamma_learnable=False)
    anchor = ConeAnchor(cfg)
    assert not anchor.gamma_logit.requires_grad
    assert abs(anchor.gamma().item() - cfg["anchor_gamma_init"]) < 1e-12
