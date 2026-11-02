"""Win-rate significance statistics (P2-I).

Distilled per P2-I of from
`scripts/analysis/bootstrap_confidence_intervals.py`. Only the reusable, path-free statistical
functions are promoted; the path-coupled bits (CANONICAL_RESULTS, discover_all_evals,
print_table) stay in the source script.

**No scipy dependency** — the binomial CDF is a pure-Python regularized incomplete beta
(Lentz continued fraction); the bootstrap uses numpy only.
"""
import math

import numpy as np


def bootstrap_win_rate_ci(
    wins: int, valid_pairs: int, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for a win rate.

    Treats each pair as a Bernoulli(p) trial with p = wins / valid_pairs, draws `n_boot`
    resampled win rates, and returns the (alpha/2, 1-alpha/2) percentile interval.

    Returns (nan, nan) if `valid_pairs` is 0.
    """
    if valid_pairs == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    p = wins / valid_pairs
    boot_wins = rng.binomial(n=valid_pairs, p=p, size=n_boot)
    boot_rates = boot_wins / valid_pairs
    lo = float(np.percentile(boot_rates, 100 * alpha / 2))
    hi = float(np.percentile(boot_rates, 100 * (1 - alpha / 2)))
    return (lo, hi)


def _regularized_incomplete_beta(
    x: float, a: float, b: float, max_iter: int = 200, tol: float = 1e-12
) -> float:
    """Regularized incomplete beta I_x(a, b) via Lentz's continued fraction (pure Python)."""
    if x < 0.0 or x > 1.0:
        raise ValueError(f"x must be in [0, 1], got {x}")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0

    # Symmetry relation for numerical stability.
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a, max_iter, tol)

    log_front = (
        a * math.log(x)
        + b * math.log(1.0 - x)
        - math.log(a)
        - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    )
    front = math.exp(log_front)

    TINY = 1e-30
    f = TINY
    c = f
    d = 0.0
    for m in range(max_iter):
        for step in range(2):
            if step == 0:
                if m == 0:
                    num = 1.0
                else:
                    num = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
            else:
                num = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
            d = 1.0 + num * d
            if abs(d) < TINY:
                d = TINY
            c = 1.0 + num / c
            if abs(c) < TINY:
                c = TINY
            d = 1.0 / d
            delta = c * d
            f *= delta
            if abs(delta - 1.0) < tol:
                return front * f
    return front * f  # did not fully converge — best estimate


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial CDF P(X <= k), X ~ Binomial(n, p), via the incomplete-beta identity."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return _regularized_incomplete_beta(1.0 - p, n - k, k + 1)


def binomial_p_value(wins: int, valid_pairs: int) -> float:
    """One-sided binomial test p-value, H0: WR <= 0.5 vs H1: WR > 0.5.

    p = P(X >= wins | p=0.5) = 1 - CDF(wins - 1; n, 0.5). Pure Python (no scipy), accurate to
    ~1e-10. Returns nan if `valid_pairs` is 0.
    """
    if valid_pairs == 0:
        return float("nan")
    return float(1.0 - _binomial_cdf(wins - 1, valid_pairs, 0.5))
