"""
Quick single-portfolio demo. For the full Monte Carlo study run `benchmark.py`.

Draws one return panel from a known factor model, then prints the mean-variance
weights each estimator produces alongside the oracle (true-parameter) weights.
"""

import numpy as np

from portfolio_optimizer import (
    sample_covariance,
    ledoit_wolf_covariance,
    nodewise_precision,
    markowitz_weights,
)
from benchmark import factor_model, evaluate


def main():
    T, N = 60, 30                      # a mildly high-dimensional regime
    mu_true, Sigma_true = factor_model(N, seed=7)
    rng = np.random.default_rng(2024)
    R = rng.multivariate_normal(mu_true, Sigma_true, size=T)
    mu_hat = R.mean(axis=0)

    w_oracle = markowitz_weights(mu_true, cov=Sigma_true)

    Sigma_scm = sample_covariance(R)
    Sigma_lw, shrink = ledoit_wolf_covariance(R)
    Theta = nodewise_precision(R)

    portfolios = {
        "Oracle": w_oracle,
        "Sample (SCM)": markowitz_weights(mu_hat, cov=Sigma_scm),
        "Ledoit-Wolf": markowitz_weights(mu_hat, cov=Sigma_lw),
        "Nodewise (OLS)": markowitz_weights(mu_hat, precision=Theta),
    }

    print(f"Regime: T={T} observations, N={N} assets")
    print(f"Ledoit-Wolf estimated shrinkage intensity: {shrink:.3f}\n")
    print(f"{'Portfolio':<16}{'OOS Return':>12}{'OOS Vol':>10}{'OOS Sharpe':>13}"
          f"{'MaxWeight':>11}")
    print("-" * 62)
    for name, w in portfolios.items():
        ret, vol, sharpe = evaluate(w, mu_true, Sigma_true)
        print(f"{name:<16}{ret:>12.4f}{vol:>10.4f}{sharpe:>13.4f}"
              f"{np.max(np.abs(w)):>11.3f}")


if __name__ == "__main__":
    main()
