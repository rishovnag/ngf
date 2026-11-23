"""The Euclidean control and SPD-SRU run the filter's schedule."""
import numpy as np
import torch

from ngf.baselines import (VechGRU, match_hidden_size, spdsru_forecast,
                           vech_gru_forecast)
from ngf.config import load_config
from ngf.model import NGF

T, N, K, FIT, VAL = 150, 6, 2, 80, 105


def _data(seed=0):
    rng = np.random.RandomState(seed)
    Sig = np.stack([1e-4 * (np.eye(N) + (W := rng.randn(N, 24)) @ W.T / 24)
                    for _ in range(T)])
    return Sig, rng.randn(T, 4)


def _cfg(**kw):
    base = dict(k=K, gru_hidden=12, gain_hidden=6, seq_len=12, batch_size=4,
                epochs=3, warmup_epochs=1, early_stopping_patience=5,
                horizons=[1, 5], spdsru_channels=2, spdsru_scales=2)
    base.update(kw)
    return load_config(**base)


def _count_steps(monkeypatch):
    calls = {"n": 0}
    real = torch.optim.Adam.step

    def step(self, *a, **k):
        calls["n"] += 1
        return real(self, *a, **k)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    return calls


def test_no_schedule_switches_remain():
    """One schedule for every estimated model: the pre-November-2026
    switches are gone, so a stale configuration file cannot bring the
    lighter control schedule or the short iterated alignment back."""
    cfg = load_config()
    for key in ("vech_recipe", "spdsru_recipe", "legacy_iterated_alignment",
                "spdsru_steps_per_epoch", "vech_coords"):
        assert key not in cfg


def test_vech_gru_takes_the_filters_number_of_updates(monkeypatch):
    Sig, exog = _data()
    cfg = _cfg(warmup_epochs=2)
    per_epoch = max(1, (FIT - 12 - 5) // (4 * 12 // 4))   # train_ngf formula
    calls = _count_steps(monkeypatch)
    fc = vech_gru_forecast(Sig, FIT, VAL, cfg, K, seed=0, exog=exog)
    assert calls["n"] == per_epoch * cfg["epochs"]
    hist = vech_gru_forecast.last_history
    assert len(hist) == cfg["epochs"]
    assert hist[0]["lr"] < cfg["lr"]          # warmup epoch
    for h in (1, 5):
        ok = ~np.isnan(fc[h]).any(axis=(1, 2))
        assert ok.sum() == T - h
        assert np.linalg.eigvalsh(fc[h][ok]).min() > 0


def test_vech_gru_uses_exogenous_inputs_and_stays_parameter_matched():
    cfg = _cfg()
    target = sum(p.numel() for p in NGF(N, K, cfg).parameters())
    for n_x in (0, 4):
        h = match_hidden_size(N, K, cfg, n_exog=n_x)
        net = VechGRU(N, h, n_exog=n_x)
        assert net.gru.input_size == N * (N + 1) // 2 + n_x
        n = sum(p.numel() for p in net.parameters())
        assert abs(n - target) / target < 0.05
    Sig, exog = _data()
    with_x = vech_gru_forecast(Sig, FIT, VAL, cfg, K, seed=0, exog=exog)
    without = vech_gru_forecast(Sig, FIT, VAL, cfg, K, seed=0)
    assert not np.allclose(with_x[1][5:], without[1][5:])


def test_spdsru_takes_the_filters_number_of_updates(monkeypatch):
    Sig, _ = _data()
    cfg = _cfg(epochs=2, warmup_epochs=2)
    per_epoch = max(1, (FIT - 12 - 5) // (4 * 12 // 4))
    calls = _count_steps(monkeypatch)
    fc, _ = spdsru_forecast(Sig, FIT, VAL, cfg, seed=0)
    assert calls["n"] == per_epoch * 2
    assert np.linalg.eigvalsh(fc[5][~np.isnan(fc[5][:, 0, 0])]).min() > 0
    hist = spdsru_forecast.last_history
    assert len(hist) == 2 and hist[0]["lr"] < cfg["lr"]     # warmup epoch
