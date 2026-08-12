"""Cone-fusion filter: nesting propositions, PD by construction,
gradient flow, freeze_base."""
import numpy as np
import torch

from ngf.baselines import ewma_forecast
from ngf.model import NGF, filter_series
from ngf.state import qlike

from ngf2.config import load_config
from ngf2.fusion import ConeFusionFilter, filter_series_fused

DTYPE = torch.float64


def _cfg(**kw):
    base = dict(k=2, n_exog=0, variant="fc", band_enabled=False)
    base.update(kw)
    return load_config(**base)


def _exog(T):
    return torch.zeros(T, 0, dtype=DTYPE)


def test_beta_zero_recovers_v1_ngf(spd_series):
    """Prop. 1a: beta -> 0 reproduces the base NGF forecasts exactly."""
    cfg = _cfg(fixed_beta=0.0)
    torch.manual_seed(0)
    model = ConeFusionFilter(8, 2, cfg).to(DTYPE)
    # give the base nontrivial dynamics
    for p in model.base.parameters():
        p.data = 0.01 * torch.randn_like(p)
    T = spd_series.shape[0]
    res = filter_series_fused(model, spd_series, _exog(T), cfg,
                              horizons=(1,))
    res_base = filter_series(model.base, spd_series, _exog(T), cfg,
                             horizons=(1,))
    err = (res["one_step"] - res_base["one_step"]).abs().max().item()
    assert err < 1e-12, err


def test_beta_one_linear_recovers_ewma(spd_series):
    """Prop. 1b: beta -> 1, linear anchor, gamma = 1 - lambda reproduces
    the RiskMetrics EWMA baseline exactly."""
    lam = 0.94
    cfg = _cfg(fixed_beta=1.0, anchor_space="linear", fuse_space="linear",
               anchor_gamma_init=1 - lam, anchor_gamma_learnable=False)
    model = ConeFusionFilter(8, 2, cfg).to(DTYPE)
    T = spd_series.shape[0]
    res = filter_series_fused(model, spd_series, _exog(T), cfg,
                              horizons=(1,))
    ew = ewma_forecast(spd_series.numpy(), lam, (1,))
    fused = res["one_step"].numpy()
    for i in range(fused.shape[0]):
        t = i + 2
        assert np.abs(fused[i] - ew[1][t]).max() < 1e-12


def test_fused_forecasts_pd_both_spaces(spd_series):
    T = spd_series.shape[0]
    for fuse_space in ("linear", "log"):
        for anchor_space in ("linear", "log"):
            cfg = _cfg(fuse_space=fuse_space, anchor_space=anchor_space)
            torch.manual_seed(1)
            model = ConeFusionFilter(8, 2, cfg).to(DTYPE)
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data + 0.01 * torch.randn_like(p)
            res = filter_series_fused(model, spd_series, _exog(T), cfg,
                                      horizons=(1, 5))
            ev = torch.linalg.eigvalsh(res["one_step"])[..., 0]
            assert (ev > 0).all(), (fuse_space, anchor_space)


def test_untrained_beta_is_half(spd_series):
    """Zero-initialized gain head: the untrained filter starts midway
    between its nested endpoints."""
    cfg = _cfg()
    model = ConeFusionFilter(8, 2, cfg).to(DTYPE)
    T = spd_series.shape[0]
    res = filter_series_fused(model, spd_series, _exog(T), cfg,
                              horizons=(1,))
    assert torch.allclose(res["betas"],
                          torch.full_like(res["betas"], 0.5), atol=1e-9)


def test_sequence_loss_gradients_flow(spd_series):
    cfg = _cfg()
    model = ConeFusionFilter(8, 2, cfg).to(DTYPE)
    from ngf.state import decompose
    T = 12
    Sig = spd_series[:T].unsqueeze(0)                       # (1, T, N, N)
    obs_seq = [decompose(Sig[:, t], 2) for t in range(T)]
    x_seq = torch.zeros(1, T, 0, dtype=DTYPE)
    loss, info = model.sequence_loss(obs_seq, x_seq, Sig)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad
             and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    assert np.isfinite(info["mean_beta"])
    # gamma and beta head receive gradient
    assert model.anchor.gamma_logit.grad is not None


def test_freeze_base_trains_only_fusion(spd_series):
    cfg = _cfg(freeze_base=True)
    model = ConeFusionFilter(8, 2, cfg).to(DTYPE)
    base_params = set(id(p) for p in model.base.parameters())
    for p in model.base.parameters():
        assert not p.requires_grad
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0
    assert all(id(p) not in base_params for p in trainable)


def test_fused_beats_or_matches_endpoints_oracle(spd_series):
    """Sanity, not a theorem: on this smooth series some beta in (0,1)
    should not be catastrophically worse than both endpoints."""
    T = spd_series.shape[0]
    losses = {}
    for b in (0.0, 0.5, 1.0):
        cfg = _cfg(fixed_beta=b, anchor_gamma_learnable=False)
        model = ConeFusionFilter(8, 2, cfg).to(DTYPE)
        res = filter_series_fused(model, spd_series, _exog(T),
                                  cfg, horizons=(1,))
        q = qlike(res["one_step"], spd_series[2:]).mean().item()
        losses[b] = q
    assert losses[0.5] < max(losses[0.0], losses[1.0]) + 1e-9
