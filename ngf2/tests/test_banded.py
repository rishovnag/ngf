"""Banded residual correction: masks, Gershgorin PD guarantee,
recursion, amplitude/gain gradients."""
import torch

from ngf.state import decompose, qlike, reconstruct

from ngf2.banded import (ResidualCorrector, band_mask, factored_lam_min_lb,
                         gershgorin_tau, make_mask, masked_residual,
                         sector_mask)
from ngf2.config import load_config

DTYPE = torch.float64


def test_band_mask_support():
    m = band_mask(6, 2)
    assert m.diagonal().sum() == 0
    assert m[0, 1] == 1 and m[0, 2] == 1 and m[0, 3] == 0
    assert torch.equal(m, m.T)


def test_sector_mask_support():
    m = sector_mask([0, 0, 1, 1, 1])
    assert m.diagonal().sum() == 0
    assert m[0, 1] == 1 and m[0, 2] == 0
    assert m[2, 3] == 1 and m[2, 4] == 1
    assert torch.equal(m, m.T)


def test_make_mask_validates_labels():
    cfg = load_config(band_mode="sector", sector_labels=[0, 1])
    try:
        make_mask(cfg, 5)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_masked_residual_zero_diag(spd_batch):
    s = decompose(spd_batch, 2)
    m = band_mask(spd_batch.shape[-1], 3)
    R = masked_residual(spd_batch, s, m)
    assert R.diagonal(dim1=-2, dim2=-1).abs().max() == 0
    assert torch.allclose(R, R.transpose(-2, -1))


def test_gershgorin_pd_guarantee_adversarial():
    """Even for a huge hostile correction, the damped sum stays PD."""
    N, B = 8, 16
    g = torch.Generator().manual_seed(7)
    prior = torch.eye(N, dtype=DTYPE).expand(B, N, N) * 0.01
    E = torch.randn(B, N, N, generator=g, dtype=DTYPE) * 100.0
    E = 0.5 * (E + E.transpose(-2, -1))
    E = E - torch.diag_embed(E.diagonal(dim1=-2, dim2=-1))
    lb = torch.full((B,), 0.01, dtype=DTYPE)
    tau = gershgorin_tau(lb, E, rho=0.9)
    H = prior + tau[:, None, None] * E
    ev = torch.linalg.eigvalsh(H)[..., 0]
    assert (ev > 0).all()
    assert (tau <= 1.0).all() and (tau > 0).all()


def test_tau_inactive_for_small_corrections():
    N = 6
    prior_lb = torch.tensor([1.0], dtype=DTYPE)
    E = 0.001 * band_mask(N, 1).unsqueeze(0)
    tau = gershgorin_tau(prior_lb, E, rho=0.9)
    assert torch.allclose(tau, torch.ones_like(tau))


def test_corrector_end_to_end_pd_and_grads(spd_batch):
    N = spd_batch.shape[-1]
    cfg = load_config(band_mode="bandwidth", bandwidth=2,
                      sector_labels=list(range(N)))
    corr = ResidualCorrector(N, cfg)
    s = decompose(spd_batch, 2)
    P = reconstruct(s)
    E = corr.init_state(spd_batch)
    E = corr.step(E, spd_batch, s)
    H, tau = corr.correct(P, E, factored_lam_min_lb(s))
    ev = torch.linalg.eigvalsh(H)[..., 0]
    assert (ev > 0).all()
    loss = qlike(H, spd_batch).mean()
    loss.backward()
    assert corr.gamma_logit.grad is not None
    assert torch.isfinite(corr.gamma_logit.grad)
    assert corr.c_raw.grad is not None


def test_oracle_band_correction_improves_qlike(spd_series):
    """On a series whose truth has a banded residual, adding the masked
    residual back must reduce the oracle state's QLIKE."""
    k = 2
    s = decompose(spd_series, k)
    P = reconstruct(s)
    m = band_mask(spd_series.shape[-1], 2)
    E = masked_residual(spd_series, s, m)
    lb = factored_lam_min_lb(s)
    tau = gershgorin_tau(lb, E, 0.9)
    Pc = P + tau[:, None, None] * E
    q0 = qlike(P, spd_series).mean().item()
    q1 = qlike(Pc, spd_series).mean().item()
    assert q1 < q0
