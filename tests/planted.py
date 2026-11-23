"""Planted data for the tests: a factor subspace that rotates at constant
geodesic velocity inside a fixed 2-plane of Gr(N, 2), observed with
Wishart noise (nu degrees of freedom), the statistical model of a
realized covariance."""
import numpy as np
from scipy.linalg import expm


def make_planted(T: int = 160, N: int = 8, k: int = 2, omega: float = 0.02,
                 nu: int = 40, seed: int = 0):
    """Returns (U_true (T, N, k), Sigma_true (T, N, N), Sigma_obs (T, N, N))."""
    rng = np.random.RandomState(seed)
    # skew generator of an ambient rotation -> constant-speed subspace path
    A = np.zeros((N, N))
    A[0, 2], A[2, 0] = -1.0, 1.0
    A[1, 3], A[3, 1] = -1.0, 1.0
    U0 = np.zeros((N, k)); U0[0, 0] = 1.0; U0[1, 1] = 1.0
    lam_true = np.array([1.0, 0.5])
    sig2 = 0.05
    Us, Sigmas_true, Sigmas_obs = [], [], []
    for t in range(T):
        U = expm(omega * t * A) @ U0
        S_true = (U * lam_true) @ U.T + sig2 * np.eye(N)
        L = np.linalg.cholesky(S_true / nu)
        X = L @ rng.randn(N, nu)
        Us.append(U); Sigmas_true.append(S_true); Sigmas_obs.append(X @ X.T)
    return np.stack(Us), np.stack(Sigmas_true), np.stack(Sigmas_obs)
