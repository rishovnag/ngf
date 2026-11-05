"""Synthetic validation on planted subspace dynamics (paper Sec. VI-A).

Ground truth: U*_t rotates at constant geodesic velocity inside a fixed
2-plane of Gr(8, 2); observations carry Wishart noise (nu = 40), the
correct statistical model of an RCOV proxy.

Checks (also asserted as unit tests):
  (a) the *untrained* filter's tracked subspace error falls below that of
      decomposing each noisy observation independently — the geodesic
      update smooths measurement noise;
  (b) training closes most of the remaining gap to the irreducible
      proxy-noise floor (QLIKE of the true generating covariance against
      the noisy observations), with every forecast positive definite.
"""
from __future__ import annotations

import numpy as np
import torch

from .geometry import grassmann_dist
from .model import filter_series, NGF
from .state import decompose
from .train import train_ngf, DTYPE


def make_planted(T: int = 160, N: int = 8, k: int = 2, omega: float = 0.02,
                 nu: int = 40, seed: int = 0):
    """Constant-velocity rotating subspace + Wishart observation noise."""
    rng = np.random.RandomState(seed)
    # skew generator of an ambient rotation -> constant-speed subspace path
    A = np.zeros((N, N))
    A[0, 2], A[2, 0] = -1.0, 1.0
    A[1, 3], A[3, 1] = -1.0, 1.0
    U0 = np.zeros((N, k)); U0[0, 0] = 1.0; U0[1, 1] = 1.0
    lam_true = np.array([1.0, 0.5])
    sig2 = 0.05
    from scipy.linalg import expm
    Us, Sigmas_true, Sigmas_obs = [], [], []
    for t in range(T):
        R = expm(omega * t * A)
        U = R @ U0
        S_true = (U * lam_true) @ U.T + sig2 * np.eye(N)
        L = np.linalg.cholesky(S_true / nu)
        X = L @ rng.randn(N, nu)
        S_obs = X @ X.T
        Us.append(U); Sigmas_true.append(S_true); Sigmas_obs.append(S_obs)
    return (np.stack(Us), np.stack(Sigmas_true), np.stack(Sigmas_obs))


def run_synthetic(cfg: dict, T: int = 160, seed: int = 0, train: bool = True):
    cfg = dict(cfg)
    cfg.update({"k": 2, "n_exog": 1, "horizons": [1], "seq_len": 32,
                "batch_size": 8, "epochs": cfg.get("epochs", 15),
                "early_stopping_patience": 5})
    U_true, S_true, S_obs = make_planted(T=T, seed=seed)
    N, k = 8, 2
    Sig = torch.as_tensor(S_obs, dtype=DTYPE)
    exog = torch.zeros(T, 1, dtype=DTYPE)
    Ut = torch.as_tensor(U_true, dtype=DTYPE)

    # per-observation decomposition error (no filtering)
    obs = decompose(Sig, k)
    err_obs = grassmann_dist(obs.U, Ut).numpy()

    # untrained filter
    torch.manual_seed(seed)
    model0 = NGF(N, k, cfg).to(DTYPE)
    res0 = filter_series(model0, Sig, exog, cfg, horizons=(1,))
    err_untrained = grassmann_dist(res0["U_filtered"],
                                   Ut[1:]).numpy()

    out = {
        "err_obs_mean": float(err_obs.mean()),
        "err_untrained_mean": float(err_untrained.mean()),
        "err_obs": err_obs, "err_untrained": err_untrained,
    }

    if train:
        store = {"subsampled": S_obs,
                 "exog": np.zeros((T, 1), dtype=float)}
        model, info = train_ngf(store, cfg, seed=seed, verbose=False)
        res1 = filter_series(model, Sig, exog, cfg, horizons=(1,))
        err_trained = grassmann_dist(res1["U_filtered"], Ut[1:]).numpy()
        # QLIKE of one-step forecasts vs noisy obs, and irreducible floor
        from .evaluation import qlike_np
        q_model = np.nanmean([qlike_np(res1["one_step"][i].numpy(),
                                       S_obs[i + 2])
                              for i in range(T - 2)])
        q_floor = np.nanmean([qlike_np(S_true[t], S_obs[t])
                              for t in range(2, T)])
        q_untrained = np.nanmean([qlike_np(res0["one_step"][i].numpy(),
                                           S_obs[i + 2])
                                  for i in range(T - 2)])
        pd_ok = all(np.linalg.eigvalsh(res1["one_step"][i].numpy()).min() > 0
                    for i in range(T - 2))
        out.update({
            "err_trained_mean": float(err_trained.mean()),
            "qlike_untrained": float(q_untrained),
            "qlike_trained": float(q_model),
            "qlike_floor": float(q_floor),
            "all_forecasts_pd": bool(pd_ok),
            "history": info["history"],
        })
    return out
