"""
Monte Carlo benchmark: how covariance-estimation error propagates into
Markowitz portfolios.

Each trial draws a fresh in-sample return panel from a known factor model,
estimates weights with three methods (sample covariance, Ledoit-Wolf shrinkage,
nodewise-regression precision), and scores each portfolio against the *true*
population parameters. Because the true mean and covariance are known, realized
out-of-sample risk and Sharpe are computed exactly rather than approximated on a
finite hold-out sample, giving low-variance, reproducible comparisons.

Run:
    python benchmark.py            # prints tables and writes results/performance.png
"""

import os
import numpy as np

from portfolio_optimizer import (
    sample_covariance,
    ledoit_wolf_covariance,
    nodewise_precision,
    markowitz_weights,
)


def factor_model(N, n_factors=3, seed=0):
    """
    Build a realistic ground-truth (mu, Sigma) from a low-rank factor model:
    Sigma = B @ Sigma_f @ B' + D, with idiosyncratic noise D. This is the
    standard structure for equity returns and yields a dense, full-rank
    covariance that the estimators genuinely have to work for.
    """
    rng = np.random.default_rng(seed)
    B = rng.normal(0.0, 1.0, size=(N, n_factors))          # factor loadings
    factor_vars = rng.uniform(0.01, 0.04, size=n_factors)
    Sigma_f = np.diag(factor_vars)
    idio = rng.uniform(0.02, 0.06, size=N)                  # idiosyncratic vars
    Sigma = B @ Sigma_f @ B.T + np.diag(idio)

    # Annualized-style expected returns with a modest cross-sectional spread.
    mu = rng.uniform(0.03, 0.09, size=N)
    return mu, Sigma


def evaluate(weights, mu_true, Sigma_true):
    """Population (true) out-of-sample metrics for a weight vector."""
    ret = float(weights @ mu_true)
    var = float(weights @ Sigma_true @ weights)
    vol = np.sqrt(max(var, 0.0))
    sharpe = ret / vol if vol > 0 else 0.0
    return ret, vol, sharpe


ESTIMATORS = ("Sample (SCM)", "Ledoit-Wolf", "Nodewise (OLS)")


def weights_for(name, R, mu_hat):
    if name == "Sample (SCM)":
        # SCM is singular when N >= T; fall back to the pseudo-inverse so the
        # naive baseline still produces *a* portfolio (its whole weakness).
        Sigma = sample_covariance(R)
        try:
            return markowitz_weights(mu_hat, cov=Sigma)
        except np.linalg.LinAlgError:
            return markowitz_weights(mu_hat, precision=np.linalg.pinv(Sigma))
    if name == "Ledoit-Wolf":
        Sigma, _ = ledoit_wolf_covariance(R)
        return markowitz_weights(mu_hat, cov=Sigma)
    if name == "Nodewise (OLS)":
        Theta = nodewise_precision(R)
        return markowitz_weights(mu_hat, precision=Theta)
    raise ValueError(name)


def run_regime(T, N, n_trials=400, base_seed=1000):
    """Average metrics across `n_trials` independent in-sample draws."""
    mu_true, Sigma_true = factor_model(N, seed=7)

    # Oracle: mean-variance weights from the true parameters (best achievable).
    w_oracle = markowitz_weights(mu_true, cov=Sigma_true)
    oracle_sharpe = evaluate(w_oracle, mu_true, Sigma_true)[2]

    acc = {name: {"vol": [], "sharpe": [], "dist": []} for name in ESTIMATORS}

    for t in range(n_trials):
        rng = np.random.default_rng(base_seed + t)
        R = rng.multivariate_normal(mu_true, Sigma_true, size=T)
        mu_hat = R.mean(axis=0)

        for name in ESTIMATORS:
            w = weights_for(name, R, mu_hat)
            _, vol, sharpe = evaluate(w, mu_true, Sigma_true)
            acc[name]["vol"].append(vol)
            acc[name]["sharpe"].append(sharpe)
            acc[name]["dist"].append(np.linalg.norm(w - w_oracle))

    summary = {}
    for name in ESTIMATORS:
        summary[name] = {
            "vol": float(np.mean(acc[name]["vol"])),
            "sharpe": float(np.mean(acc[name]["sharpe"])),
            "dist": float(np.mean(acc[name]["dist"])),
        }
    return summary, oracle_sharpe


REGIMES = [
    ("Low-dim  (T=250, N=10)", 250, 10),
    ("Medium   (T=60,  N=30)", 60, 30),
    ("High-dim (T=40,  N=50)", 40, 50),
]


def print_table(all_results):
    header = f"{'Regime':<24}{'Estimator':<17}{'OOS Vol':>10}{'OOS Sharpe':>13}{'Wt.Dist':>10}"
    print(header)
    print("-" * len(header))
    for regime_label, summary, oracle_sharpe in all_results:
        best = max(summary, key=lambda n: summary[n]["sharpe"])
        for i, name in enumerate(ESTIMATORS):
            s = summary[name]
            mark = "  <-- best" if name == best else ""
            label = regime_label if i == 0 else ""
            print(f"{label:<24}{name:<17}{s['vol']:>10.4f}{s['sharpe']:>13.4f}"
                  f"{s['dist']:>10.4f}{mark}")
        print(f"{'':<24}{'(oracle Sharpe)':<17}{'':>10}{oracle_sharpe:>13.4f}")
        print("-" * len(header))


def make_plot(all_results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = [r[0].split()[0] for r in all_results]
    x = np.arange(len(regimes))
    width = 0.25
    colors = {"Sample (SCM)": "#c44e52", "Ledoit-Wolf": "#4c72b0",
              "Nodewise (OLS)": "#55a868"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    for j, name in enumerate(ESTIMATORS):
        sharpes = [res[1][name]["sharpe"] for res in all_results]
        ax1.bar(x + (j - 1) * width, sharpes, width, label=name, color=colors[name])
    oracle = [res[2] for res in all_results]
    ax1.plot(x, oracle, "k--o", label="Oracle", linewidth=1.4, markersize=5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes)
    ax1.set_ylabel("Out-of-sample Sharpe (higher is better)")
    ax1.set_title("Realized Sharpe by estimator and regime")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    for j, name in enumerate(ESTIMATORS):
        vols = [res[1][name]["vol"] for res in all_results]
        ax2.bar(x + (j - 1) * width, vols, width, label=name, color=colors[name])
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes)
    ax2.set_ylabel("Out-of-sample volatility (lower is better)")
    ax2.set_title("Realized portfolio risk by estimator and regime")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Covariance estimation quality drives Markowitz performance",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"\nSaved figure -> {path}")


def main():
    print("Monte Carlo comparison of covariance estimators for Markowitz "
          "portfolios\n(400 trials per regime, factor-model ground truth)\n")
    all_results = []
    for label, T, N in REGIMES:
        summary, oracle_sharpe = run_regime(T, N)
        all_results.append((label, summary, oracle_sharpe))
    print_table(all_results)
    make_plot(all_results, os.path.join("results", "performance.png"))


if __name__ == "__main__":
    main()
