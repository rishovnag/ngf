"""Fitting to the deseasonalized covariance (cfg["deseasonalize"]): the
phase factors use the training region only, the transformation is undone
exactly, QLIKE does not depend on the scale a model was fitted on, and
EWMA under the transformation is the diurnally adjusted EWMA."""
import numpy as np

from ngf.baselines import diurnal_ewma_forecast, ewma_forecast
from ngf.config import load_config
from ngf.data import deseasonalize_store, phase_factors, reseasonalize
from ngf.evaluation import qlike_series

T, N, B, FIT, VAL = 400, 4, 5, 240, 320
HZ = (1, 5)


def _store(seed=0):
    rng = np.random.RandomState(seed)
    bid = np.arange(T) % B
    level = np.array([2.3, 0.6, 0.5, 0.65, 0.95])[bid]
    W = rng.randn(T, N, 3 * N)
    Sig = 1e-4 * level[:, None, None] * (
        np.eye(N) + W @ W.transpose(0, 2, 1) / (3 * N))
    ret = rng.randn(T, N) * np.sqrt(1e-4 * level)[:, None]
    return {"rcov": Sig, "block_ret": ret,
            "block_id": bid, "exog": rng.randn(T, 4)}


def test_default_is_off():
    assert load_config()["deseasonalize"] is False


def test_factors_use_the_training_region_only_and_average_to_one():
    st = _store()
    des, season = deseasonalize_store(st, FIT, B)
    pert = dict(st, rcov=st["rcov"].copy())
    pert["rcov"][FIT:] *= 7.0                 # anything after FIT
    _, season2 = deseasonalize_store(pert, FIT, B)
    assert np.array_equal(season["s_b"], season2["s_b"])
    assert np.array_equal(season["s_b"],
                          phase_factors(st["rcov"], st["block_id"],
                                        FIT, B))
    assert season["s_b"][0] > 1.5 > season["s_b"][2]   # the open is the peak
    tot = np.trace(des["rcov"][:FIT], axis1=1, axis2=2)
    by_phase = [tot[st["block_id"][:FIT] == b].mean() for b in range(B)]
    assert np.allclose(by_phase, by_phase[0], rtol=1e-12)   # flat after it


def test_every_series_is_rescaled_and_the_input_store_is_untouched():
    st = _store()
    keep = {k: v.copy() for k, v in st.items()}
    des, season = deseasonalize_store(st, FIT, B)
    f = season["factor"]
    assert f.shape == (T,) and np.array_equal(f, season["s_b"][st["block_id"]])
    assert np.allclose(des["rcov"] * f[:, None, None], st["rcov"], rtol=1e-13)
    assert np.allclose(des["block_ret"] * np.sqrt(f)[:, None],
                       st["block_ret"], rtol=1e-13)
    assert des["exog"] is st["exog"]
    for k in st:
        assert np.array_equal(st[k], keep[k])


def test_qlike_is_the_same_on_either_scale():
    st = _store()
    des, season = deseasonalize_store(st, FIT, B)
    fc = ewma_forecast(des["rcov"], 0.94, HZ)       # fitted scale
    raw = reseasonalize(fc, season)                       # original scale
    idx = np.arange(VAL, T)
    for h in HZ:
        a = qlike_series(fc[h], des["rcov"], idx)
        b = qlike_series(raw[h], st["rcov"], idx)
        assert np.allclose(a, b, rtol=1e-10, atol=1e-10)
        # the forecast of block t carries the factor of block t
        assert np.allclose(raw[h][idx], fc[h][idx]
                           * season["factor"][idx, None, None])
    assert reseasonalize(fc, None) is fc


def test_ewma_under_the_transformation_is_the_diurnal_ewma():
    st = _store()
    des, season = deseasonalize_store(st, FIT, B)
    raw = reseasonalize(ewma_forecast(des["rcov"], 0.94, HZ), season)
    ref, info = diurnal_ewma_forecast(st["rcov"], st["block_id"], FIT,
                                      VAL, HZ, lam_grid=(0.94,), n_phase=B)
    for h in HZ:
        assert info["lambda"][h] == 0.94
        assert np.allclose(raw[h][h:], ref[h][h:], rtol=1e-12, atol=0.0)
