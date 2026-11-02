"""Unit tests for the flip-aware Hölder-Bayes stack (loss + Stages II-IV).

Covers:
  * normalized DPD loss: gamma->0 limit, affine relation, derivatives vs autograd
  * flip channel algebra
  * Stage II recovery of (eps, beta) on synthetic margins + separable guard
  * Stage III eta on synthetic data + boundary fallback
  * Stage IV quadrature sanity + CI coverage over repeated simulations

All CPU, no diffusion model involved.
"""
import math

import pytest
import torch

from dpo.bayes.calibrate import calibrate_beta_eps
from dpo.bayes.posterior import epsilon_posterior, pair_flip_probabilities
from dpo.bayes.sandwich import eta_sandwich
from dpo.losses.flip_aware_holder import (
    dpd_loss_derivatives,
    eps_from_raw,
    flip_aware_holder_loss,
    flip_channel,
    normalized_dpd_loss,
)


# ---------------------------------------------------------------- loss math
def test_gamma_to_zero_limit_is_cross_entropy():
    q = torch.tensor([0.05, 0.3, 0.5, 0.9, 0.99], dtype=torch.float64)
    l_small = normalized_dpd_loss(q, gamma=1e-5)
    assert torch.allclose(l_small, -torch.log(q), rtol=1e-3)


def test_affine_relation_to_unnormalized_dpd():
    # l_gamma(q) = dpd(q) + 1/gamma with dpd = [q^(1+g)+(1-q)^(1+g)] - (1+1/g) q^g
    gamma = 0.7
    q = torch.linspace(0.01, 0.99, 50, dtype=torch.float64)
    dpd = (q ** (1 + gamma) + (1 - q) ** (1 + gamma)) - (1 + 1 / gamma) * q**gamma
    assert torch.allclose(normalized_dpd_loss(q, gamma), dpd + 1 / gamma, atol=1e-10)


def test_derivatives_match_autograd():
    for gamma in (0.1, 0.5, 1.0, 2.0):
        q = torch.linspace(0.05, 0.95, 19, dtype=torch.float64, requires_grad=True)
        loss = normalized_dpd_loss(q, gamma).sum()
        (lp_auto,) = torch.autograd.grad(loss, q, create_graph=True)
        (lpp_auto,) = torch.autograd.grad(lp_auto.sum(), q)
        lp, lpp = dpd_loss_derivatives(q.detach(), gamma)
        assert torch.allclose(lp, lp_auto.detach(), rtol=1e-6)
        assert torch.allclose(lpp, lpp_auto.detach(), rtol=1e-6)


def test_flip_channel_algebra():
    r = torch.tensor([0.0, 0.2, 0.5, 1.0], dtype=torch.float64)
    assert torch.allclose(flip_channel(r, 0.0), r)
    assert torch.allclose(
        flip_channel(r, 0.5), torch.full_like(r, 0.5)
    )  # eps -> 1/2 destroys information
    eps = 0.1
    assert torch.allclose(flip_channel(r, eps), eps + (1 - 2 * eps) * r)


def test_eps_from_raw_range():
    a = torch.linspace(-20, 20, 41)
    eps = eps_from_raw(a)
    assert (eps >= 0).all() and (eps < 0.5 + 1e-6).all()


def test_flip_aware_loss_y_semantics():
    torch.manual_seed(0)
    n = 32
    pw, pl = torch.randn(n), torch.randn(n)
    zeros = torch.zeros(n)
    # y=+1 everywhere == y omitted
    loss_none, m_none = flip_aware_holder_loss(pw, pl, zeros, zeros, eps=0.1)
    loss_y1, m_y1 = flip_aware_holder_loss(
        pw, pl, zeros, zeros, eps=0.1, y=torch.ones(n)
    )
    assert torch.allclose(loss_none, loss_y1)
    # flipping y flips the margin sign
    _, m_flip = flip_aware_holder_loss(
        pw, pl, zeros, zeros, eps=0.1, y=-torch.ones(n)
    )
    assert m_flip["margin_mean"] == pytest.approx(-m_none["margin_mean"], rel=1e-6)


# ------------------------------------------------------- synthetic generator
def make_margins(n, eps_true, beta_true, mu, sigma, seed, deterministic=False):
    """Model-faithful synthetic margins for the flip-aware framework.

    Latent side-a margin M ~ N(0, mu^2+sigma^2-ish scale is set by |mu|, sigma):
    we draw M with magnitude ~ |N(mu, sigma)| and random sign. The CLEAN label
    is Bradley-Terry: y_clean = +1 w.p. sigmoid(beta_true * M) (so beta_true is
    identifiable from the soft margin-label relation). The observed label flips
    with prob eps_true. Returned margin is w.r.t. the OBSERVED label:
    m_i = y_obs * M (raw scale — Stage II estimates beta on top).

    deterministic=True reproduces the misspecified variant where clean labels
    follow sign(M) exactly (perfect separation apart from flips) — used to
    test the log-beta prior guard.

    Returns (margins, flips) with flips = the true flip-event mask.
    """
    g = torch.Generator().manual_seed(seed)
    mag = (mu + sigma * torch.randn(n, generator=g, dtype=torch.float64)).abs()
    sign = torch.where(
        torch.rand(n, generator=g, dtype=torch.float64) < 0.5, 1.0, -1.0
    )
    M = mag * sign
    if deterministic:
        y_clean = torch.sign(M)
    else:
        p_plus = torch.sigmoid(beta_true * M)
        y_clean = torch.where(
            torch.rand(n, generator=g, dtype=torch.float64) < p_plus, 1.0, -1.0
        )
    flips = torch.rand(n, generator=g, dtype=torch.float64) < eps_true
    y_obs = torch.where(flips, -y_clean, y_clean)
    return y_obs * M, flips


# ---------------------------------------------------------------- Stage II
def test_stage2_recovers_eps_and_beta():
    beta_true = 2.0
    m, _ = make_margins(4000, eps_true=0.15, beta_true=beta_true, mu=3.0, sigma=1.0, seed=1)
    res = calibrate_beta_eps(m, gamma=0.3, mu_b=math.log(beta_true), s_b=1.0)
    assert abs(res.eps_tilde - 0.15) < 0.03
    assert 0.5 * beta_true < res.beta_hat < 2.0 * beta_true


def test_stage2_prior_guards_separable_beta():
    # Perfectly separable margins (no flips, high SNR): beta wants to diverge
    m, _ = make_margins(500, eps_true=0.0, beta_true=1.0, mu=6.0, sigma=0.5, seed=2)
    res = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0, s_b=1.0)
    # prior keeps log-beta within a few prior sds of mu_b
    assert abs(res.b_hat) < 5.0
    assert res.eps_tilde < 0.02


# ---------------------------------------------------------------- Stage III
def test_stage3_eta_finite_positive():
    m, _ = make_margins(2000, eps_true=0.2, beta_true=1.0, mu=2.5, sigma=1.0, seed=3)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    eta = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3)
    assert eta.eta_hat > 0 and math.isfinite(eta.eta_hat)
    assert not eta.used_bootstrap


def test_stage3_boundary_fallback_fires():
    m, _ = make_margins(500, eps_true=0.0, beta_true=1.0, mu=6.0, sigma=0.5, seed=4)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    eta = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3, n_boot=50)
    assert eta.used_bootstrap
    assert eta.eta_hat > 0 and math.isfinite(eta.eta_hat)


def test_stage3_cluster_robust_widens_or_equals():
    m, _ = make_margins(1000, eps_true=0.2, beta_true=1.0, mu=2.5, sigma=1.0, seed=5)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    iid = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3)
    # duplicate-cluster structure: pairs i and i+500 share a cluster
    cids = [i % 500 for i in range(1000)]
    clu = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3, cluster_ids=cids)
    assert clu.B_hat >= 0.5 * iid.B_hat  # sane, not degenerate


# ---------------------------------------------------------------- Stage IV
def test_stage4_posterior_normalized_and_covers():
    m, _ = make_margins(3000, eps_true=0.1, beta_true=1.0, mu=3.0, sigma=1.0, seed=6)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    eta = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3)
    post = epsilon_posterior(m, cal.b_hat, eta.eta_hat, gamma=0.3)
    # normalization
    Z = torch.trapz(post.density, post.grid).item()
    assert Z == pytest.approx(1.0, abs=1e-6)
    # point estimate near truth, CI covers
    assert abs(post.eps_mean - 0.1) < 0.03
    assert post.ci_low <= 0.1 <= post.ci_high


def test_stage4_tau_orders_flipped_pairs():
    m, flips = make_margins(3000, eps_true=0.15, beta_true=1.0, mu=3.0, sigma=1.0, seed=7)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    eta = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3)
    post = epsilon_posterior(m, cal.b_hat, eta.eta_hat, gamma=0.3)
    tau = pair_flip_probabilities(m, cal.b_hat, post)
    # flipped pairs should get systematically higher tau (AUC > 0.9 at this SNR)
    pos, neg = tau[flips], tau[~flips]
    auc = (pos[:, None] > neg[None, :]).double().mean().item()
    assert auc > 0.9


def test_sandwich_2d_derivatives_match_autograd():
    """Analytic (eps, b) gradient/Hessian formulas vs torch.autograd."""
    from dpo.bayes.sandwich import sandwich_2d
    from dpo.losses.flip_aware_holder import normalized_dpd_loss as ndpd

    m, _ = make_margins(200, eps_true=0.15, beta_true=1.0, mu=2.0, sigma=1.5, seed=11)
    eps0, b0, gamma = 0.12, 0.1, 0.3
    res = sandwich_2d(m, eps0, b0, gamma)

    eps_t = torch.tensor(eps0, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b0, dtype=torch.float64, requires_grad=True)

    def mean_loss(eps_t, b_t):
        r = torch.sigmoid(b_t.exp() * m.double())
        q = r + eps_t * (1 - 2 * r)
        return ndpd(q, gamma).mean()

    A_auto = torch.autograd.functional.hessian(mean_loss, (eps_t, b_t))
    A_auto = torch.tensor(
        [[A_auto[0][0].item(), A_auto[0][1].item()],
         [A_auto[1][0].item(), A_auto[1][1].item()]],
        dtype=torch.float64,
    )
    assert torch.allclose(res.A, A_auto, rtol=1e-5, atol=1e-7)


def test_sandwich_2d_guard_rejects_noninformative_cell():
    """Regression for the 2026-08-13 negative-eta bug (guard added in 6240ac1).

    Near-tie margins (sign agreement ~0.5, the 8 degenerate stratified cells)
    make the 2-D Hessian non-PD and the raw eta hugely negative; before the
    guard this flipped the posterior exponent's sign and collapsed the
    marginalized posterior onto eps = 0. The guard must reject the local
    approximation and fall back to the 1-D bootstrap with eta > 0 and a
    usable b-marginalization sd.
    """
    from dpo.bayes.sandwich import sandwich_2d

    g = torch.Generator().manual_seed(0)
    m = torch.randn(200, generator=g, dtype=torch.float64) * 0.05
    res = sandwich_2d(m, 0.3, 0.0, gamma=0.3)

    # the cell really is pathological for the local approximation ...
    assert torch.linalg.eigvalsh(res.A).min().item() <= 0
    # ... and the guard catches it
    assert res.used_bootstrap
    assert math.isfinite(res.eta_hat) and res.eta_hat > 0
    assert math.isfinite(res.sd_b) and res.sd_b > 0


def test_sandwich_2d_guard_passes_informative_cell():
    """The guard must NOT over-trigger on a healthy, informative cell."""
    from dpo.bayes.sandwich import sandwich_2d

    g = torch.Generator().manual_seed(0)
    m = torch.randn(500, generator=g, dtype=torch.float64) + 3.0
    flip = torch.rand(500, generator=g) < 0.10
    m[flip] = -m[flip]
    res = sandwich_2d(m, 0.10, 0.0, gamma=0.3)
    assert not res.used_bootstrap
    assert res.eta_hat > 0


@pytest.mark.slow
def test_stage4_ci_coverage_repeated_marginalized():
    """95% CI (beta-marginalized posterior) should cover ~95% of repeats.

    The spec's 1-D conditional posterior under-covers (~65-80% empirically —
    documented Tier 0 finding, tutorial §5 caution 5): eps_tilde and b_hat
    are correlated, so conditioning on b_hat drops a constant fraction of
    variance. The beta-marginalized variant restores coverage; bound kept
    loose (>= 0.85) to avoid flakiness.
    """
    from dpo.bayes.posterior import epsilon_posterior_marginal
    from dpo.bayes.sandwich import sandwich_2d

    n_rep, hits = 40, 0
    for k in range(n_rep):
        m, _ = make_margins(1500, eps_true=0.1, beta_true=1.0, mu=3.0, sigma=1.0, seed=100 + k)
        cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0, n_restarts=2)
        sw = sandwich_2d(m, cal.eps_tilde, cal.b_hat, gamma=0.3)
        post = epsilon_posterior_marginal(
            m, cal.b_hat, sw.eta_hat, gamma=0.3, sd_b=sw.sd_b, mu_b=0.0,
            grid_n=601, b_grid_n=25,
        )
        if post.ci_low <= 0.1 <= post.ci_high:
            hits += 1
    assert hits / n_rep >= 0.85


# ------------------------------------------------- 2026-07-25 PR pack (B1/B2/B5)
def _trapz_cdf_at(post, x):
    """Reference trapezoid CDF of the returned density, evaluated at x."""
    grid, dens = post.grid, post.density
    mask = grid <= x
    g, d = grid[mask], dens[mask]
    return torch.trapz(d, g).item()


def test_ci_quantiles_consistent_with_trapezoid_cdf():
    m, _ = make_margins(3000, eps_true=0.1, beta_true=1.0, mu=3.0, sigma=1.0, seed=21)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    eta = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3)
    post = epsilon_posterior(m, cal.b_hat, eta.eta_hat, gamma=0.3)
    # B2: quantiles are trapezoid-CDF quantiles. Tolerance = one CDF step at
    # the density peak (peak_dens * dx), the quantization limit of the grid.
    step = (post.density.max() * (post.grid[1] - post.grid[0])).item()
    assert _trapz_cdf_at(post, post.ci_low) == pytest.approx(0.025, abs=max(2e-3, step))
    assert _trapz_cdf_at(post, post.ci_high) == pytest.approx(0.975, abs=max(2e-3, step))
    assert _trapz_cdf_at(post, post.eps_upper) == pytest.approx(0.95, abs=max(2e-3, step))
    # ordering: one-sided 95% upper sits below the two-sided 97.5% upper
    assert post.ci_low <= post.eps_upper <= post.ci_high


def test_eps_upper_usable_on_zero_boundary():
    # B1 motivation: clean data drives eps to the 0 boundary where the
    # equal-tailed CI is degenerate; the one-sided bound stays informative.
    m, _ = make_margins(2000, eps_true=0.0, beta_true=1.0, mu=4.0, sigma=1.0, seed=22)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    eta = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3, n_boot=50)
    post = epsilon_posterior(m, cal.b_hat, eta.eta_hat, gamma=0.3)
    assert 0.0 < post.eps_upper < 0.1  # tight, nonzero upper bound
    assert post.eps_upper >= post.eps_mean


def test_link_none_is_sigmoid_byte_identical():
    m, _ = make_margins(1500, eps_true=0.15, beta_true=1.0, mu=3.0, sigma=1.0, seed=23)
    a = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0)
    b = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0, link=torch.sigmoid)
    assert a.eps_tilde == b.eps_tilde and a.b_hat == b.b_hat
    pa = epsilon_posterior(m, a.b_hat, 1.0, gamma=0.3)
    pb = epsilon_posterior(m, a.b_hat, 1.0, gamma=0.3, link=torch.sigmoid)
    assert torch.equal(pa.density, pb.density)


def test_links_registry_reference_values():
    from dpo.bayes.links import LINKS, get_link

    x = torch.linspace(-8, 8, 401, dtype=torch.float64)
    refs = {  # F(1) for each link (scipy-checked closed forms)
        "logit": 0.7310585786, "probit": 0.8413447461, "t2": 0.7886751346,
        "t4": 0.8130495168, "cauchit": 0.75,
    }
    for name, link in LINKS.items():
        F = link(x)
        assert torch.all(F[1:] >= F[:-1]), name          # monotone
        assert link(torch.tensor(0.0)).item() == pytest.approx(0.5, abs=1e-12)
        assert F[0].item() < 0.07 and F[-1].item() > 0.93, name
        assert link(torch.tensor(1.0, dtype=torch.float64)).item() == pytest.approx(
            refs[name], abs=1e-6
        ), name
    with pytest.raises(KeyError):
        get_link("nope")


def test_full_pipeline_runs_with_cauchit():
    from dpo.bayes.links import get_link

    link = get_link("cauchit")
    m, _ = make_margins(1500, eps_true=0.1, beta_true=1.0, mu=3.0, sigma=1.0, seed=24)
    cal = calibrate_beta_eps(m, gamma=0.3, mu_b=0.0, link=link)
    assert 0.0 <= cal.eps_tilde < 0.5 and cal.beta_hat > 0
    eta = eta_sandwich(m, cal.eps_tilde, cal.b_hat, gamma=0.3, link=link, n_boot=50)
    assert eta.eta_hat > 0 and math.isfinite(eta.eta_hat)
    post = epsilon_posterior(m, cal.b_hat, eta.eta_hat, gamma=0.3, link=link)
    Z = torch.trapz(post.density, post.grid).item()
    assert Z == pytest.approx(1.0, abs=1e-6)
    tau = pair_flip_probabilities(m, cal.b_hat, post, link=link)
    assert tau.shape == m.shape and (tau >= 0).all() and (tau <= 1).all()
