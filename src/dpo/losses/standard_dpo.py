"""Standard DPO loss function.

L_dpo = -log(σ(β * margin))

where margin = improvement_score(winner) - improvement_score(loser)
"""
import torch
import torch.nn.functional as F


def standard_dpo_loss(
    policy_winner_scores: torch.Tensor,
    policy_loser_scores: torch.Tensor,
    reference_winner_scores: torch.Tensor,
    reference_loser_scores: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    apply_T: bool = True,
    T: int = 1000,
    per_step_norm: str = "none",
    per_step_norm_eps: float = 1e-3,
    sigma_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute standard DPO loss.

    Args:
        policy_winner_scores: Log-likelihood proxy for winner under policy model. Shape (B,)
        policy_loser_scores: Log-likelihood proxy for loser under policy model. Shape (B,)
        reference_winner_scores: Log-likelihood proxy for winner under reference model. Shape (B,)
        reference_loser_scores: Log-likelihood proxy for loser under reference model. Shape (B,)
        beta: Preference sharpness parameter. Lower = stronger preference enforcement.
        label_smoothing: Label smoothing factor for robustness to noisy preferences.
        reduction: "mean" (default) or "none" for per-sample losses.
        apply_T: If True (default), multiply margin by T (diffusion horizon) to use
            the paper's σ-arg scale β·T·g_θ(t) (material_dpo.tex line 316-321).
            apply_T=False reverts to the historical v1.2-diag-log scale β·margin.
        T: Diffusion horizon (timesteps); used only when apply_T=True. Default 1000
            (DiffCSP's standard schedule). Training overrides this with the model's
            actual beta_scheduler.timesteps when --apply_T is set.

    Returns:
        loss: Scalar loss tensor (or per-sample if reduction="none").
        metrics: Dict with monitoring metrics.
    """
    # Log-ratio differences
    pi_logratios = policy_winner_scores - policy_loser_scores
    ref_logratios = reference_winner_scores - reference_loser_scores

    # DPO margin: how much more the policy prefers the winner vs reference
    margin = pi_logratios - ref_logratios

    # Phase 3.0: per-step margin normalization (mirrors holder_dpo_loss)
    scale = None
    if per_step_norm == "batch":
        scale = margin.std().clamp_min(per_step_norm_eps)
        margin = margin / scale
    elif per_step_norm == "schedule":
        if sigma_t is None:
            raise ValueError("per_step_norm='schedule' requires sigma_t")
        sigma_t_scalar = sigma_t.mean() if sigma_t.numel() > 1 else sigma_t
        scale = (sigma_t_scalar ** 2 + per_step_norm_eps) ** 0.5
        margin = margin / scale.clamp_min(per_step_norm_eps)

    # σ-arg: β·margin (default) or β·T·margin (paper-faithful, Phase 1.3)
    if apply_T:
        if T is None:
            raise ValueError("apply_T=True but T not provided to standard_dpo_loss")
        sigma_scale = beta * T
    else:
        sigma_scale = beta
    sigma_arg = sigma_scale * margin

    # Standard DPO loss: -log(σ(σ_arg))
    losses = (
        -F.logsigmoid(sigma_arg) * (1 - label_smoothing)
        - F.logsigmoid(-sigma_arg) * label_smoothing
    )

    loss = losses if reduction == "none" else losses.mean()

    # Monitoring metrics.
    # NOTE (scale): `chosen/rejected_reward_mean` are on the β scale and are kept
    # byte-for-byte as they have always been, so historical runs stay comparable.
    # They are NOT the scale the loss operates on: sigma_arg uses β·T when
    # apply_T=True, i.e. a factor T=1000 larger. The `*_sigma_scale` keys below
    # report the same quantities on the σ-arg scale — use those when comparing
    # against margin/sigma_arg magnitudes.
    # Caveat: under per_step_norm != "none" the margin is additionally divided by
    # `scale`, which is not reflected in either reward key.
    chosen_rewards = beta * (policy_winner_scores - reference_winner_scores).detach()
    rejected_rewards = beta * (policy_loser_scores - reference_loser_scores).detach()
    chosen_rewards_sigma = sigma_scale * (
        policy_winner_scores - reference_winner_scores
    ).detach()
    rejected_rewards_sigma = sigma_scale * (
        policy_loser_scores - reference_loser_scores
    ).detach()

    metrics = {
        "loss": losses.mean().item(),
        "margin_mean": margin.mean().item(),
        "margin_std": margin.std().item(),
        "chosen_reward_mean": chosen_rewards.mean().item(),
        "rejected_reward_mean": rejected_rewards.mean().item(),
        "chosen_reward_mean_sigma_scale": chosen_rewards_sigma.mean().item(),
        "rejected_reward_mean_sigma_scale": rejected_rewards_sigma.mean().item(),
        "reward_accuracy": (margin > 0).float().mean().item(),
        "per_step_margin_scale": (
            scale.item() if scale is not None and per_step_norm in ("batch", "schedule")
            else 1.0
        ),
    }

    return loss, metrics
