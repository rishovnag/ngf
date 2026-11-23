"""The fused filter: its two limits, positive definiteness, gradients,
the frozen recipe, horizon alignment and an end-to-end estimation."""
import numpy as np
import torch

from ngf.baselines import ewma_forecast
from ngf.config import load_config
from ngf.fusion import (FusedFilter, build_model, filter_series_fused,
                        fusion_forecasts, train_fusion)
from ngf.model import filter_series
from ngf.state import decompose

DTYPE = torch.float64


def _cfg(**kw):
    return load_config(**{"k": 2, "n_exog": 0, **kw})


def _exog(T):
    return torch.zeros(T, 0, dtype=DTYPE)


def test_weight_zero_is_the_filter(spd_series):
    cfg = _cfg(beta_clamp=[0.0, 0.0])
    torch.manual_seed(0)
    model = FusedFilter(8, 2, cfg).to(DTYPE)
    for p in model.base.parameters():          # nontrivial dynamics
        p.data = 0.01 * torch.randn_like(p)
    T = spd_series.shape[0]
    res = filter_series_fused(model, spd_series, _exog(T), cfg, horizons=(1,))
    ref = filter_series(model.base, spd_series, _exog(T), cfg, horizons=(1,))
    assert (res["one_step"] - ref["one_step"]).abs().max().item() < 1e-12


def test_weight_one_at_the_initial_rate_is_riskmetrics_ewma(spd_series):
    lam = 0.94
    cfg = _cfg(beta_clamp=[1.0, 1.0], anchor_gamma_init=1 - lam)
    model = FusedFilter(8, 2, cfg).to(DTYPE)
    T = spd_series.shape[0]
    res = filter_series_fused(model, spd_series, _exog(T), cfg, horizons=(1,))
    ew = ewma_forecast(spd_series.numpy(), lam, (1,))
    fused = res["one_step"].numpy()
    for i in range(fused.shape[0]):
        assert np.abs(fused[i] - ew[1][i + 2]).max() < 1e-12
    assert abs(res["gamma"] - (1 - lam)) < 1e-12


def test_forecasts_are_positive_definite(spd_series):
    cfg = _cfg()
    torch.manual_seed(1)
    model = FusedFilter(8, 2, cfg).to(DTYPE)
    for p in model.parameters():
        p.data = p.data + 0.01 * torch.randn_like(p)
    T = spd_series.shape[0]
    res = filter_series_fused(model, spd_series, _exog(T), cfg,
                              horizons=(1, 5))
    assert (torch.linalg.eigvalsh(res["one_step"])[..., 0] > 0).all()
    for M in res["iterated"][5].values():
        assert torch.linalg.eigvalsh(M)[0] > 0


def test_weight_is_one_half_before_estimation(spd_series):
    cfg = _cfg()
    model = FusedFilter(8, 2, cfg).to(DTYPE)
    T = spd_series.shape[0]
    res = filter_series_fused(model, spd_series, _exog(T), cfg, horizons=(1,))
    assert torch.allclose(res["betas"], torch.full_like(res["betas"], 0.5),
                          atol=1e-9)


def test_gradients_reach_the_rate_and_the_weight_network(spd_series):
    cfg = _cfg()
    model = FusedFilter(8, 2, cfg).to(DTYPE)
    T = 12
    Sig = spd_series[:T].unsqueeze(0)                       # (1, T, N, N)
    obs_seq = [decompose(Sig[:, t], 2) for t in range(T)]
    loss, info = model.sequence_loss(obs_seq, torch.zeros(1, T, 0, dtype=DTYPE),
                                     Sig)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert np.isfinite(info["mean_beta"])
    assert model.anchor.gamma_logit.grad is not None


def test_frozen_recipe_estimates_only_rate_and_weight():
    model = FusedFilter(8, 2, _cfg(freeze_base=True)).to(DTYPE)
    base = {id(p) for p in model.base.parameters()}
    assert not any(p.requires_grad for p in model.base.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(id(p) not in base for p in trainable)


def test_forecasts_respect_the_horizon():
    """The h-step forecast of block t depends on observations through
    block t - h only, for the filter and for the smoother alike."""
    T, N, S, HZ = 120, 6, 90, (1, 5)
    rng = np.random.RandomState(0)
    Sig = np.stack([1e-4 * (np.eye(N) + (W := rng.randn(N, 24)) @ W.T / 24)
                    for _ in range(T)])
    st = {"rcov": Sig, "exog": rng.randn(T, 4)}
    Sig2 = Sig.copy()
    Sig2[S] = 3.0 * Sig2[S]
    st2 = {**st, "rcov": Sig2}
    cfg = load_config(k=2, gru_hidden=10, gain_hidden=5, beta_hidden=5,
                      horizons=list(HZ))
    torch.manual_seed(0)
    m = build_model(N, cfg, seed=0)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    a = fusion_forecasts(m, st, cfg)[0]
    b = fusion_forecasts(m, st2, cfg)[0]
    for h in HZ:
        first = next(t for t in range(T) if np.isfinite(a[h][t]).all()
                     and not np.allclose(a[h][t], b[h][t], rtol=1e-9, atol=0.0))
        assert first == S + h, h


def test_estimation_runs_end_to_end():
    T, N = 160, 6
    g = torch.Generator().manual_seed(0)
    X = torch.randn(T, N, N, generator=g, dtype=DTYPE)
    Sig = (X @ X.transpose(-2, -1) / N + 0.3 * torch.eye(N, dtype=DTYPE)).numpy()
    store = {"rcov": Sig, "exog": np.zeros((T, 0))}
    cfg = load_config(k=2, n_exog=0, gru_hidden=8, gain_hidden=4,
                      beta_hidden=4, seq_len=12, batch_size=4, epochs=1,
                      warmup_epochs=0, early_stopping_patience=5,
                      horizons=[1, 2], seeds=[0])
    model, info = train_fusion(store, cfg, seed=0, verbose=False)
    assert np.isfinite(info["best_val_qlike"])
    fc, res = fusion_forecasts(model, store, cfg)
    assert fc[1].shape == (T, N, N)
    valid = ~np.isnan(fc[1]).any(axis=(1, 2))
    assert valid.sum() > T - 5
    assert (np.linalg.eigvalsh(fc[1][valid])[:, 0] > 0).all()
