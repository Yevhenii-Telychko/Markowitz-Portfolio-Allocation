"""
Covariance / precision estimators for Markowitz mean-variance optimization.

Mean-variance optimal weights are proportional to Sigma^{-1} @ mu, so the whole
problem hinges on estimating the *inverse* covariance (precision) matrix well.
The sample covariance matrix (SCM) is a notoriously poor input: it is noisy when
the number of assets N is comparable to the sample length T, and singular (non
invertible) once N >= T. This module implements three estimators and a small
optimizer so their downstream portfolios can be compared head to head:

    1. sample_covariance      - the naive baseline (SCM)
    2. ledoit_wolf_covariance - analytical linear shrinkage toward a scaled identity
    3. nodewise_precision     - neighborhood (OLS) regression that estimates the
                                precision matrix directly, which is exactly the
                                object mean-variance optimization needs.

References
----------
Ledoit & Wolf (2004), "A well-conditioned estimator for large-dimensional
    covariance matrices", Journal of Multivariate Analysis.
Meinshausen & Buhlmann (2006), "High-dimensional graphs and variable selection
    with the Lasso" (nodewise / neighborhood regression).
"""

import numpy as np


def _demean(R):
    """Return column-demeaned returns (T x N)."""
    return R - R.mean(axis=0, keepdims=True)


def sample_covariance(R):
    """
    Sample covariance matrix (SCM), the maximum-likelihood estimator for
    Gaussian returns.

    Parameters
    ----------
    R : np.ndarray (T x N)
        Asset returns.

    Returns
    -------
    Sigma : np.ndarray (N x N)
    """
    Rc = _demean(R)
    T = R.shape[0]
    return (Rc.T @ Rc) / (T - 1)


def ledoit_wolf_covariance(R):
    """
    Ledoit-Wolf (2004) linear shrinkage of the SCM toward a scaled identity.

    The estimator is a convex combination  (1 - a) * S + a * m * I  where
    m = trace(S) / N is the average variance and the shrinkage intensity `a`
    is chosen analytically to minimize expected squared Frobenius error. This
    guarantees an invertible, well-conditioned matrix even when N > T.

    Parameters
    ----------
    R : np.ndarray (T x N)

    Returns
    -------
    Sigma : np.ndarray (N x N)
        Shrunk covariance estimate.
    shrinkage : float
        Estimated optimal shrinkage intensity in [0, 1].
    """
    Rc = _demean(R)
    T, N = Rc.shape

    S = (Rc.T @ Rc) / T                     # MLE sample covariance (1/T scaling)
    m = np.trace(S) / N                      # average variance
    F = m * np.eye(N)                        # shrinkage target

    d2 = np.sum((S - F) ** 2)                # ||S - F||_F^2  (dispersion of S)

    # b2 = (1/T^2) * sum_t ||x_t x_t' - S||_F^2, vectorized:
    #   sum_t ||x_t x_t'||_F^2 = sum_t ||x_t||^4,   and cross term collapses to T||S||^2
    norms4 = (np.sum(Rc ** 2, axis=1)) ** 2  # ||x_t||^4 for each observation
    b2 = (norms4.sum() - T * np.sum(S ** 2)) / (T ** 2)
    b2 = max(0.0, min(b2, d2))               # clip to [0, d2]

    shrinkage = b2 / d2 if d2 > 0 else 0.0
    Sigma = shrinkage * F + (1.0 - shrinkage) * S
    return Sigma, shrinkage


def nodewise_precision(R, ridge=None):
    """
    Estimate the precision matrix Theta = Sigma^{-1} by neighborhood regression.

    For each asset i we regress its returns on the returns of every *other*
    asset,  R_i = R_{-i} @ beta_i + eps_i. Standard partial-correlation algebra
    then gives a row of the precision matrix:

        Theta_ii = 1 / var(eps_i)
        Theta_ij = -beta_ij / var(eps_i)     (j != i)

    A ridge penalty keeps the per-asset regressions well posed when T is small
    relative to N (the regression is otherwise underdetermined for T <= N). The
    raw estimate is symmetrized and projected to the nearest positive-definite
    matrix so it is a valid precision matrix.

    Parameters
    ----------
    R : np.ndarray (T x N)
    ridge : float or None
        L2 penalty for the nodewise regressions. If None, a small data-scaled
        default (1e-2 * mean variance) is used.

    Returns
    -------
    Theta : np.ndarray (N x N)
        Symmetric positive-definite precision estimate.
    """
    Rc = _demean(R)
    T, N = Rc.shape

    if ridge is None:
        ridge = 1e-2 * np.mean(np.var(Rc, axis=0))

    Theta = np.zeros((N, N))
    for i in range(N):
        idx = np.arange(N) != i
        X = Rc[:, idx]                       # T x (N-1) regressors
        y = Rc[:, i]                         # T target

        # Ridge solution: beta = (X'X + ridge*I)^{-1} X'y
        XtX = X.T @ X + ridge * np.eye(N - 1)
        beta = np.linalg.solve(XtX, X.T @ y)

        resid = y - X @ beta
        tau2 = np.mean(resid ** 2)           # residual (conditional) variance
        tau2 = max(tau2, 1e-12)

        Theta[i, i] = 1.0 / tau2
        Theta[i, idx] = -beta / tau2

    Theta = 0.5 * (Theta + Theta.T)          # symmetrize
    return _nearest_pd(Theta)


def _nearest_pd(A, eps=1e-10):
    """Project a symmetric matrix to the nearest positive-definite one by
    clipping eigenvalues at a small positive floor."""
    w, V = np.linalg.eigh(A)
    w_clipped = np.clip(w, eps, None)
    return (V * w_clipped) @ V.T


def markowitz_weights(mu, cov=None, precision=None, long_only=False):
    """
    Tangency (maximum-Sharpe) mean-variance weights, w proportional to
    Sigma^{-1} @ mu, normalized to sum to one.

    Supply either `cov` (a covariance matrix, which is inverted) or `precision`
    (an already-inverted precision matrix, used directly and preferred when the
    estimator produces it natively).

    Parameters
    ----------
    mu : np.ndarray (N,)
        Expected returns.
    cov : np.ndarray (N x N), optional
        Covariance estimate.
    precision : np.ndarray (N x N), optional
        Precision (inverse covariance) estimate.
    long_only : bool
        If True, negative weights are clipped to zero and renormalized (a simple
        no-short projection).

    Returns
    -------
    weights : np.ndarray (N,)
        Portfolio weights summing to one.
    """
    if precision is not None:
        w_raw = precision @ mu
    elif cov is not None:
        w_raw = np.linalg.solve(cov, mu)
    else:
        raise ValueError("Provide either `cov` or `precision`.")

    total = w_raw.sum()
    if not np.isfinite(total) or abs(total) < 1e-12:
        weights = np.ones_like(mu) / len(mu)      # fallback: equal weight
    else:
        weights = w_raw / total

    if long_only:
        weights = np.clip(weights, 0.0, None)
        s = weights.sum()
        weights = weights / s if s > 1e-12 else np.ones_like(mu) / len(mu)

    return weights
