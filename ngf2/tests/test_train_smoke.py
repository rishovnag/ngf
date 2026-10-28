"""End-to-end smoke tests: tiny synthetic store, one epoch per variant."""
import numpy as np
import torch

from ngf2.config import load_config
from ngf2.train import build_model, fusion_forecasts, train_fusion

DTYPE = torch.float64


def _tiny_store(T=160, N=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(T, N, N, generator=g, dtype=DTYPE)
    Sig = (X @ X.transpose(-2, -1) / N
           + 0.3 * torch.eye(N, dtype=DTYPE)).numpy()
    return {"subsampled": Sig, "exog": np.zeros((T, 0))}


def _tiny_cfg(variant):
    return load_config(
        variant=variant, k=2, n_exog=0, gru_hidden=8, gain_hidden=4,
        beta_hidden=4, seq_len=12, batch_size=4, epochs=1,
        warmup_epochs=0, early_stopping_patience=5, horizons=[1, 2],
        sector_labels=[0, 0, 0, 1, 1, 1], band_mode="sector",
        seeds=[0])


def test_train_and_forecast_each_variant():
    store = _tiny_store()
    for variant in ("fc", "br", "fcbr"):
        cfg = _tiny_cfg(variant)
        model, info = train_fusion(store, cfg, seed=0, verbose=False)
        assert np.isfinite(info["best_val_qlike"])
        fc, res = fusion_forecasts(model, store, cfg)
        T = store["subsampled"].shape[0]
        assert fc[1].shape == (T, 6, 6)
        valid = ~np.isnan(fc[1]).any(axis=(1, 2))
        assert valid.sum() > T - 5
        ev = np.linalg.eigvalsh(fc[1][valid])[:, 0]
        assert (ev > 0).all(), variant


def test_build_model_variant_wiring():
    cfg = _tiny_cfg("br")
    m = build_model(6, cfg, seed=0)
    assert m.band is not None
    assert m.fixed_beta == 0.0
    cfg = _tiny_cfg("fc")
    m = build_model(6, cfg, seed=0)
    assert m.band is None
    cfg = _tiny_cfg("fcbr")
    m = build_model(6, cfg, seed=0)
    assert m.band is not None and m.fixed_beta is None
