# Robust Covariance Estimation for Markowitz Portfolios

Mean-variance ("Markowitz") portfolio optimization is only as good as the
covariance matrix you feed it — optimal weights are proportional to
**Σ⁻¹μ**, so *inverting* a noisy covariance estimate amplifies estimation
error. The textbook **sample covariance matrix (SCM)** is a famously poor input:
it degrades as the number of assets *N* approaches the sample length *T*, and
becomes singular once *N ≥ T*.

This project implements three covariance/precision estimators, plugs each into
the same optimizer, and runs a **Monte Carlo study** that measures how each one
performs *out of sample* across low-, medium-, and high-dimensional regimes.

## Result

400 trials per regime, with returns drawn from a known 3-factor model so that
realized risk and Sharpe can be scored against the *true* parameters:

![Out-of-sample performance by estimator and regime](results/performance.png)

| Regime | Estimator | OOS Volatility ↓ | OOS Sharpe ↑ | Dist. to oracle ↓ |
|---|---|---|---|---|
| **Low-dim** (T=250, N=10) | Sample (SCM) | 0.073 | 0.871 | 0.092 |
| | Ledoit–Wolf | 0.073 | **0.872** | 0.089 |
| | Nodewise (OLS) | 0.073 | 0.871 | 0.092 |
| **Medium** (T=60, N=30) | Sample (SCM) | 0.067 | 0.956 | 0.255 |
| | Ledoit–Wolf | 0.056 | **1.155** | 0.157 |
| | Nodewise (OLS) | 0.067 | 0.957 | 0.255 |
| **High-dim** (T=40, N=50) | Sample (SCM) | 1.532 | 0.249 | 7.770 |
| | Ledoit–Wolf | 0.043 | **1.551** | 0.131 |
| | Nodewise (OLS) | 0.088 | 0.804 | 0.384 |

**Takeaways**

- When data is plentiful (*T ≫ N*) all three estimators tie — the SCM is the
  maximum-likelihood estimator and hard to beat.
- As *N/T* grows, the SCM's inversion error explodes: in the high-dimensional
  regime its portfolios carry **~35× the risk** of the shrinkage portfolio while
  earning a fraction of the Sharpe.
- **Ledoit–Wolf shrinkage** is the most robust across every regime. **Nodewise
  regression** substantially repairs the SCM in high dimensions (Sharpe 0.25 →
  0.80) by estimating a well-conditioned precision matrix directly.

## Estimators

All three live in [`portfolio_optimizer.py`](portfolio_optimizer.py):

1. **`sample_covariance`** — the naive SCM baseline.
2. **`ledoit_wolf_covariance`** — Ledoit & Wolf (2004) analytical linear
   shrinkage toward a scaled identity. The shrinkage intensity is derived in
   closed form to minimize expected Frobenius error, guaranteeing an invertible,
   well-conditioned matrix even when *N > T*.
3. **`nodewise_precision`** — neighborhood (OLS) regression à la Meinshausen &
   Bühlmann. Each asset is regressed on all others; the residual variance and
   coefficients yield a row of the **precision matrix Θ = Σ⁻¹** directly —
   exactly the object mean-variance optimization needs. A ridge penalty keeps
   the per-asset regressions well posed when *T ≤ N*, and the result is
   symmetrized and projected to the nearest positive-definite matrix.

`markowitz_weights` then builds tangency (max-Sharpe) weights from either a
covariance matrix or a precision matrix, with an optional long-only projection.

## Project structure

```
portfolio_optimizer.py   Estimators + mean-variance optimizer (the core library)
benchmark.py             Monte Carlo study across regimes; writes results/performance.png
run_model.py             Single-portfolio demo comparing all estimators to the oracle
main.ipynb               Original exploratory notebook
requirements.txt         numpy, matplotlib
```

## How to run

```bash
pip install -r requirements.txt

python run_model.py     # quick single-portfolio comparison
python benchmark.py     # full Monte Carlo study + figure (results/performance.png)
```

## Methodology notes

- **Ground truth is a factor model** (Σ = BΣ_fB' + D), the standard structure
  for equity returns, giving a dense full-rank covariance the estimators must
  genuinely work for.
- Because the true (μ, Σ) are known, out-of-sample risk and Sharpe are computed
  **analytically from the population parameters** rather than a finite hold-out,
  yielding low-variance, reproducible comparisons.
- Every regime is averaged over **400 independent draws** with fixed seeds, so
  the ranking reflects estimator quality, not luck of a single sample.
