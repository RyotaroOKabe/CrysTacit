"""Stage IV: 1-D generalized posterior for the flip rate eps.

    pi(eps | .) ∝ pi_eps(eps) * exp{ -eta_hat * sum_i l_gamma(q_i(eps)) },
    eps in [0, 1/2)                                    (eq:epsilon-posterior)

Normalization, posterior mean, credible interval and the pair-level flip
probabilities tau_i (eq:pair-flip) are computed by dense-grid quadrature —
no sampling, no diffusion forward.
"""
from dataclasses import dataclass, field

import torch

from dpo.losses.flip_aware_holder import (
    flip_channel,
    log_prior_eps_beta,
    normalized_dpd_loss,
)


@dataclass
class PosteriorResult:
    eps_mean: float
    eps_map: float
    ci_low: float
    ci_high: float
    ci_level: float
    # One-sided upper credible bound: P(eps <= eps_upper) = ci_level.
    # Preferred summary when the posterior piles on the eps=0 boundary,
    # where the equal-tailed [ci_low, ci_high] has 0% coverage of eps=0
    # (known artifact, note deviation #5 / 2026-07-25 verification note).
    eps_upper: float
    expected_flips: float
    n_cal: int
    grid: torch.Tensor = field(repr=False)
    density: torch.Tensor = field(repr=False)  # normalized on the grid


def _cdf_quantiles(grid: torch.Tensor, dens: torch.Tensor, ci_level: float):
    """Trapezoid CDF + (ci_low, ci_high, eps_upper) quantiles.

    Trapezoid rule matches the normalization Z (the previous rectangle-rule
    cumsum disagreed with Z at O(dx); negligible at grid_n >= 1501 but now
    consistent by construction).
    """
    dx = grid[1] - grid[0]
    seg = 0.5 * (dens[1:] + dens[:-1]) * dx
    cdf = torch.cat([torch.zeros(1, dtype=dens.dtype), torch.cumsum(seg, 0)])
    cdf = cdf / cdf[-1].clamp_min(1e-300)
    n = grid.numel()

    def q(p: float) -> float:
        i = torch.searchsorted(
            cdf, torch.tensor(p, dtype=torch.float64)
        ).clamp(max=n - 1)
        return grid[i].item()

    tail = (1.0 - ci_level) / 2.0
    return q(tail), q(1.0 - tail), q(ci_level)


def epsilon_posterior(
    margins: torch.Tensor,
    b_hat: float,
    eta_hat: float,
    gamma: float,
    a_eps: float = 1.0,
    b_eps: float = 4.0,
    grid_n: int = 2001,
    ci_level: float = 0.95,
    link=None,
) -> PosteriorResult:
    """Quadrature posterior for eps on [0, 1/2).

    Args:
        margins: Cached calibration margins m_i (1-D tensor).
        b_hat: log(beta_hat) from Stage II.
        eta_hat: GBI temperature from Stage III.
        gamma: Robustness parameter.
        a_eps, b_eps: Beta prior on 2*eps (same as Stages I/II).
        grid_n: Grid points (trapezoid rule).
        ci_level: Credible-interval mass (equal-tailed; eps_upper is the
            one-sided upper bound at the same level).
        link: Optional CDF callable for r = link(beta * m) (see
            dpo.bayes.links). None = torch.sigmoid (historical behavior).
            Use the same link as the Stage II fit.

    Returns:
        PosteriorResult with mean, MAP, CI and the normalized density.
    """
    link = link or torch.sigmoid
    margins = margins.detach().double().flatten()
    n = margins.numel()
    r = link(torch.tensor(b_hat).exp() * margins)  # (n,)

    lo, hi = 1e-6, 0.5 - 1e-6
    grid = torch.linspace(lo, hi, grid_n, dtype=torch.float64)  # (G,)
    q = flip_channel(r[None, :], grid[:, None])                 # (G, n)
    energy = normalized_dpd_loss(q, gamma).sum(dim=1)           # (G,)
    log_post = log_prior_eps_beta(grid, a_eps, b_eps) - eta_hat * energy
    log_post = log_post - log_post.max()                        # stabilize
    dens = torch.exp(log_post)

    # trapezoid normalization
    Z = torch.trapz(dens, grid)
    dens = dens / Z

    eps_mean = torch.trapz(dens * grid, grid).item()
    eps_map = grid[dens.argmax()].item()
    ci_low, ci_high, eps_upper = _cdf_quantiles(grid, dens, ci_level)

    return PosteriorResult(
        eps_mean=eps_mean,
        eps_map=eps_map,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        eps_upper=eps_upper,
        expected_flips=n * eps_mean,
        n_cal=n,
        grid=grid,
        density=dens,
    )


def epsilon_posterior_marginal(
    margins: torch.Tensor,
    b_hat: float,
    eta_hat: float,
    gamma: float,
    sd_b: float,
    mu_b: float,
    s_b: float = 1.0,
    a_eps: float = 1.0,
    b_eps: float = 4.0,
    grid_n: int = 1001,
    b_grid_n: int = 41,
    b_halfwidth_sds: float = 5.0,
    ci_level: float = 0.95,
    link=None,
) -> PosteriorResult:
    """Stage IV variant: 2-D quadrature over (eps, b), marginalizing b.

    Motivation (Tier 0 finding, 2026-07-20): the spec's 1-D posterior is
    CONDITIONAL on b_hat (original note, caution #5). Because eps_tilde and
    b_hat are correlated, the conditional CI under-covers by a constant
    factor (~65-80% empirical coverage at nominal 95% in synthetic tests).
    Marginalizing b over its sandwich-scale neighborhood restores coverage.
    Use eta from sandwich.sandwich_2d (matrix-matched on the eps marginal).

    Args:
        sd_b: Sandwich sd of b_hat (EtaResult2D.sd_b) — sets the b grid range.
        mu_b, s_b: The Stage II prior on b (kept in the joint energy).
        link: Optional CDF for r = link(beta * m); None = sigmoid. NOTE:
            sandwich_2d (which supplies eta_hat and sd_b here) is
            logit-only — for non-logit links prefer the conditional
            epsilon_posterior with the 1-D eta_sandwich.
        Other args as in epsilon_posterior.
    """
    link = link or torch.sigmoid
    margins = margins.detach().double().flatten()
    n = margins.numel()

    lo, hi = 1e-6, 0.5 - 1e-6
    grid = torch.linspace(lo, hi, grid_n, dtype=torch.float64)  # (G,)
    b_grid = torch.linspace(
        b_hat - b_halfwidth_sds * sd_b,
        b_hat + b_halfwidth_sds * sd_b,
        b_grid_n,
        dtype=torch.float64,
    )

    # log-posterior on the (b, eps) grid, accumulated as logsumexp over b
    log_slices = []
    log_prior_eps = log_prior_eps_beta(grid, a_eps, b_eps)          # (G,)
    for b in b_grid:
        r = link(b.exp() * margins)                                 # (n,)
        q = flip_channel(r[None, :], grid[:, None])                 # (G, n)
        energy = normalized_dpd_loss(q, gamma).sum(dim=1)           # (G,)
        log_prior_b = -0.5 * ((b - mu_b) / s_b) ** 2
        log_slices.append(log_prior_eps + log_prior_b - eta_hat * energy)
    log_post_2d = torch.stack(log_slices, dim=0)                    # (Gb, G)
    log_post = torch.logsumexp(log_post_2d, dim=0)                  # (G,)
    log_post = log_post - log_post.max()
    dens = torch.exp(log_post)

    Z = torch.trapz(dens, grid)
    dens = dens / Z

    eps_mean = torch.trapz(dens * grid, grid).item()
    eps_map = grid[dens.argmax()].item()
    ci_low, ci_high, eps_upper = _cdf_quantiles(grid, dens, ci_level)

    return PosteriorResult(
        eps_mean=eps_mean,
        eps_map=eps_map,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=ci_level,
        eps_upper=eps_upper,
        expected_flips=n * eps_mean,
        n_cal=n,
        grid=grid,
        density=dens,
    )


def pair_flip_probabilities(
    margins: torch.Tensor, b_hat: float, post: PosteriorResult, link=None
) -> torch.Tensor:
    """Pair-level flip probabilities tau_i integrated over the eps posterior.

        tau_i(eps) = eps*(1 - r_i) / q_i(eps)          (eq:pair-flip)
        tau_i = ∫ tau_i(eps) pi(eps | .) d eps

    Returns:
        1-D tensor (n,) of posterior-averaged flip probabilities, aligned to
        the input margin order. Threshold-free audit score: higher = more
        likely the pair's label was flipped.
    """
    link = link or torch.sigmoid
    margins = margins.detach().double().flatten()
    r = link(torch.tensor(b_hat).exp() * margins)               # (n,)
    grid, dens = post.grid, post.density                        # (G,), (G,)
    q = flip_channel(r[None, :], grid[:, None])                 # (G, n)
    tau = grid[:, None] * (1.0 - r[None, :]) / q.clamp_min(1e-12)
    return torch.trapz(tau * dens[:, None], grid, dim=0)
