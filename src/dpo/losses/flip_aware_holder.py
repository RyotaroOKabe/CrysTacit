"""Flip-aware Hölder-Bayes loss.

Implements the normalized binary density-power (DPD/Hölder) score with an
explicit symmetric winner/loser flip channel:

    r_i = sigmoid(beta * T * y_i * margin_i)          (clean preference prob)
    q_i = eps + (1 - 2*eps) * r_i                     (flip channel)
    loss = l_gamma(q_i)                               (normalized DPD score)

    l_gamma(q) = { 1 + gamma*[q^(1+gamma) + (1-q)^(1+gamma)]
                   - (1+gamma)*q^gamma } / gamma

Properties (tested in tests/test_flip_aware_holder.py):
  * gamma -> 0 limit: l_gamma(q) -> -log(q)  (cross-entropy)
  * eps = 0: q = r, reduces to a plain normalized-DPD preference loss
  * affine transform of the binary DPD score => same MAP minimizer per gamma

           flip_aware_holder_bayes_diffcsp.tex (eq:dpd-loss, eq:flip-channel)

This module is ADDITIVE: nothing in holder_dpo.py / standard_dpo.py is
modified, and train_dpo only enters this code path with --loss flip_aware_holder.
"""
import math

import torch


def normalized_dpd_loss(
    q: torch.Tensor, gamma: float, q_clip: float = 1e-7
) -> torch.Tensor:
    """Normalized binary DPD/Hölder score l_gamma(q) (eq:dpd-loss).

    Args:
        q: Probability the model assigns to the OBSERVED label. Any shape.
        gamma: Robustness parameter (> 0). Small gamma ~ cross-entropy.
        q_clip: Numerical floor; q is clamped to [q_clip, 1 - q_clip].

    Returns:
        Per-element loss, same shape as q.
    """
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    q = q.clamp(q_clip, 1.0 - q_clip)
    return (
        1.0
        + gamma * (q.pow(1.0 + gamma) + (1.0 - q).pow(1.0 + gamma))
        - (1.0 + gamma) * q.pow(gamma)
    ) / gamma


def dpd_loss_derivatives(
    q: torch.Tensor, gamma: float, q_clip: float = 1e-7
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic first/second derivatives of normalized_dpd_loss w.r.t. q.

    l'(q)  = (1+gamma) * [ q^gamma - (1-q)^gamma - q^(gamma-1) ]
    l''(q) = (1+gamma) * [ gamma*q^(gamma-1) + gamma*(1-q)^(gamma-1)
                           - (gamma-1)*q^(gamma-2) ]

    gamma -> 0 checks: l' -> -1/q, l'' -> 1/q^2 (cross-entropy derivatives).
    Used by Stage III (sandwich calibration); cross-checked against autograd
    in the unit tests.
    """
    q = q.clamp(q_clip, 1.0 - q_clip)
    one_m_q = 1.0 - q
    lp = (1.0 + gamma) * (q.pow(gamma) - one_m_q.pow(gamma) - q.pow(gamma - 1.0))
    lpp = (1.0 + gamma) * (
        gamma * q.pow(gamma - 1.0)
        + gamma * one_m_q.pow(gamma - 1.0)
        - (gamma - 1.0) * q.pow(gamma - 2.0)
    )
    return lp, lpp


def flip_channel(r: torch.Tensor, eps: torch.Tensor | float) -> torch.Tensor:
    """q = eps + (1 - 2*eps) * r (eq:flip-channel).

    eps may be a float or a scalar tensor (trainable parameter).
    """
    return eps + (1.0 - 2.0 * eps) * r


def eps_from_raw(a: torch.Tensor) -> torch.Tensor:
    """eps(a) = sigmoid(a) / 2 — unconstrained reparameterization onto [0, 1/2)."""
    return 0.5 * torch.sigmoid(a)


def log_prior_eps_beta(eps: torch.Tensor, a_eps: float, b_eps: float) -> torch.Tensor:
    """log-density of the prior 2*eps ~ Beta(a_eps, b_eps), as a function of eps.

    f(eps) = 2 * Beta_pdf(2*eps; a_eps, b_eps) on eps in (0, 1/2).
    Constant terms (log 2, -log B(a,b)) are kept so values are comparable
    across (a_eps, b_eps) settings.
    """
    two_eps = (2.0 * eps).clamp(1e-12, 1.0 - 1e-12)
    log_beta_norm = (
        math.lgamma(a_eps) + math.lgamma(b_eps) - math.lgamma(a_eps + b_eps)
    )
    return (
        math.log(2.0)
        + (a_eps - 1.0) * torch.log(two_eps)
        + (b_eps - 1.0) * torch.log(1.0 - two_eps)
        - log_beta_norm
    )


def flip_aware_holder_loss(
    policy_winner_scores: torch.Tensor,
    policy_loser_scores: torch.Tensor,
    reference_winner_scores: torch.Tensor,
    reference_loser_scores: torch.Tensor,
    beta: float = 0.05,
    gamma: float = 0.3,
    eps: torch.Tensor | float = 0.0,
    y: torch.Tensor | None = None,
    reduction: str = "mean",
    apply_T: bool = True,
    T: int = 1000,
    **_unused,
) -> tuple[torch.Tensor, dict]:
    """Flip-aware Hölder loss with the holder_dpo_loss-compatible signature.

    Args:
        policy_*/reference_* scores: Improvement scores as in holder_dpo_loss.
            NOTE the wrapper passes zeros as reference scores (reference is
            already folded into the improvement scores) — unchanged here.
        beta: Pilot DPO logit scale beta^(0) (calibrated post-hoc in Stage II).
        gamma: Robustness parameter of the normalized DPD score.
        eps: Flip rate. Float for a fixed value, or a scalar tensor (e.g.
            eps_from_raw(a) with trainable a) to learn it jointly (Stage I).
        y: Optional per-pair labels in {-1, +1} from the canonicalized loader.
            None (default) means winner-first data, i.e. y = +1 everywhere —
            byte-compatible with existing datasets.
        reduction: "mean" or "none".
        apply_T / T: sigma-arg scale beta*T*margin, as in holder_dpo_loss.

    Returns:
        (loss, metrics)
    """
    pi_logratios = policy_winner_scores - policy_loser_scores
    ref_logratios = reference_winner_scores - reference_loser_scores
    margin = pi_logratios - ref_logratios

    if y is not None:
        margin = y.to(margin.dtype) * margin

    if apply_T:
        if T is None:
            raise ValueError("apply_T=True but T not provided")
        sigma_arg = beta * T * margin
    else:
        sigma_arg = beta * margin

    r = torch.sigmoid(sigma_arg)
    q = flip_channel(r, eps)
    losses = normalized_dpd_loss(q, gamma)
    loss = losses if reduction == "none" else losses.mean()

    eps_val = float(eps.detach()) if torch.is_tensor(eps) else float(eps)
    metrics = {
        "loss": losses.mean().item(),
        "margin_mean": margin.mean().item(),
        "margin_std": margin.std().item(),
        "r_mean": r.mean().item(),
        "q_mean": q.mean().item(),
        "eps": eps_val,
        # fraction of pairs where the model agrees with the OBSERVED label
        "reward_accuracy": (margin > 0).float().mean().item(),
    }
    return loss, metrics
