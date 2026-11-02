"""Stage II: calibrate the DPO logit scale beta_D and a provisional flip rate.

Solves the smooth 2-parameter MAP problem (eq:beta-calibration):

    (eps_tilde, b_hat) = argmin  (1/n) sum_i l_gamma(q_i(eps, b))
                                 - (1/n) log pi_eps(eps) - (1/n) log pi_b(b)

with r_i(b) = sigmoid(exp(b) * m_i),  q_i = eps + (1-2*eps) * r_i,
b = log(beta_D) ~ N(mu_b, s_b^2), and 2*eps ~ Beta(a_eps, b_eps).

Inputs are CACHED margins m_i (averaged over K diffusion evaluations BEFORE
the sigmoid, on held-out / cross-fitted pairs) — no model forward needed here.
"""
import logging
import math
from dataclasses import dataclass

import torch

from dpo.losses.flip_aware_holder import (
    eps_from_raw,
    flip_channel,
    log_prior_eps_beta,
    normalized_dpd_loss,
)

logger = logging.getLogger(__name__)


@dataclass
class CalibrationResult:
    eps_tilde: float
    beta_hat: float
    b_hat: float
    objective: float
    converged: bool
    n_cal: int
    # diagnostics
    margin_sign_purity: float  # max(frac positive, frac negative) of margins
    boundary_eps: bool         # eps_tilde stuck near 0 (or 1/2)


def _objective(
    margins: torch.Tensor,
    a_raw: torch.Tensor,
    b: torch.Tensor,
    gamma: float,
    mu_b: float,
    s_b: float,
    a_eps: float,
    b_eps: float,
    link=torch.sigmoid,
) -> torch.Tensor:
    n = margins.numel()
    eps = eps_from_raw(a_raw)
    r = link(torch.exp(b) * margins)
    q = flip_channel(r, eps)
    data_term = normalized_dpd_loss(q, gamma).mean()
    log_prior_b = -0.5 * ((b - mu_b) / s_b) ** 2 - math.log(
        s_b * math.sqrt(2.0 * math.pi)
    )
    return data_term - (log_prior_eps_beta(eps, a_eps, b_eps) + log_prior_b) / n


def calibrate_beta_eps(
    margins: torch.Tensor,
    gamma: float,
    mu_b: float,
    s_b: float = 1.0,
    a_eps: float = 1.0,
    b_eps: float = 4.0,
    n_restarts: int = 4,
    max_iter: int = 200,
    seed: int = 42,
    link=None,
) -> CalibrationResult:
    """Stage II MAP for (eps_tilde, beta_hat) on cached margins.

    Args:
        margins: 1-D tensor of cached held-out margins m_i (unscaled by beta).
        gamma: Robustness parameter (same value used downstream).
        mu_b: Prior mean of b = log(beta_D). A natural choice is
            log(beta_pilot) from Stage I training.
        s_b: Prior std of b. Guards against the separable beta -> inf solution.
        a_eps, b_eps: Beta prior on 2*eps.
        n_restarts: L-BFGS restarts from spread-out initializations (the
            2-D objective can have a flat valley when eps and beta trade off).
        max_iter: L-BFGS iterations per restart.
        seed: Restart-jitter seed (deterministic).
        link: Optional CDF callable for r = link(beta * m) (dpo.bayes.links).
            None = torch.sigmoid (historical behavior). Pass the SAME link
            to eta_sandwich / epsilon_posterior / pair_flip_probabilities.

    Returns:
        CalibrationResult with eps_tilde in [0, 1/2), beta_hat > 0.
    """
    link = link or torch.sigmoid
    margins = margins.detach().double().flatten()
    n = margins.numel()
    if n < 10:
        raise ValueError(f"Need >= 10 calibration margins, got {n}")

    frac_pos = (margins > 0).double().mean().item()
    purity = max(frac_pos, 1.0 - frac_pos)

    gen = torch.Generator().manual_seed(seed)
    # Initializations: eps near {0.02, 0.1, 0.25}, b near mu_b (+/- jitter)
    eps_inits = [0.02, 0.10, 0.25]
    best = None
    for k in range(n_restarts):
        eps0 = eps_inits[k % len(eps_inits)]
        # a_raw such that sigmoid(a)/2 = eps0
        a0 = math.log(2.0 * eps0 / (1.0 - 2.0 * eps0))
        jitter = 0.0 if k < len(eps_inits) else float(
            torch.randn(1, generator=gen) * 0.5
        )
        a_raw = torch.tensor(a0, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(mu_b + jitter, dtype=torch.float64, requires_grad=True)

        opt = torch.optim.LBFGS(
            [a_raw, b], max_iter=max_iter, line_search_fn="strong_wolfe"
        )

        def closure():
            opt.zero_grad()
            obj = _objective(margins, a_raw, b, gamma, mu_b, s_b, a_eps,
                             b_eps, link)
            obj.backward()
            return obj

        try:
            opt.step(closure)
            converged = True
        except Exception as exc:  # L-BFGS line-search failures on flat valleys
            logger.warning("L-BFGS restart %d failed: %s", k, exc)
            converged = False

        with torch.no_grad():
            obj = _objective(
                margins, a_raw, b, gamma, mu_b, s_b, a_eps, b_eps, link
            ).item()
        cand = (obj, float(eps_from_raw(a_raw.detach())), float(b.detach()), converged)
        if best is None or obj < best[0]:
            best = cand

    obj, eps_tilde, b_hat, converged = best
    return CalibrationResult(
        eps_tilde=eps_tilde,
        beta_hat=math.exp(b_hat),
        b_hat=b_hat,
        objective=obj,
        converged=converged,
        n_cal=n,
        margin_sign_purity=purity,
        boundary_eps=(eps_tilde < 1e-4 or eps_tilde > 0.5 - 1e-4),
    )
