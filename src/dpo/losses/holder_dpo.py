"""Hölder-DPO loss functions.

Implements multiple Hölder divergence variants for DPO:
- h_dpo: Direct Hölder divergence loss
- r_h_dpo: Log-domain stable Hölder loss

Reference: "Provably Robust DPO: Aligning Language Models with Noisy Feedback"
"""
import torch
import torch.nn.functional as F


def holder_loss(x: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Hölder divergence loss function.

    H_γ(x) = -(1+γ)σ(x)^γ + γσ(x)^(1+γ)

    Has redescending property: automatically down-weights outliers.

    Args:
        x: Input logits. Shape (B,)
        gamma: Hölder order parameter. Higher = more regularization.

    Returns:
        Per-sample loss. Shape (B,)
    """
    p = torch.sigmoid(x)
    return -(1.0 + gamma) * p.pow(gamma) + gamma * p.pow(gamma + 1.0)


def holder_loss_stable(x: torch.Tensor, gamma: float = 2.0, eps: float = 1e-8) -> torch.Tensor:
    """Log-domain stable Hölder loss (r_h_dpo variant).

    Works in log-space to avoid numerical issues with large exponents.
    """
    p = torch.sigmoid(x).clamp_min(eps)
    log_p = torch.log(p)
    return (
        -(1.0 + gamma) * torch.exp(gamma * log_p)
        + gamma * torch.exp((gamma + 1.0) * log_p)
    )


def holder_dpo_loss(
    policy_winner_scores: torch.Tensor,
    policy_loser_scores: torch.Tensor,
    reference_winner_scores: torch.Tensor,
    reference_loser_scores: torch.Tensor,
    beta: float = 0.1,
    gamma: float = 2.0,
    method: str = "h_dpo",
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    apply_T: bool = True,
    T: int = 1000,
    per_step_norm: str = "none",
    per_step_norm_eps: float = 1e-3,
    sigma_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute Hölder-DPO loss.

    Args:
        policy_winner_scores: Improvement score for winner under policy. Shape (B,)
        policy_loser_scores: Improvement score for loser under policy. Shape (B,)
        reference_winner_scores: Improvement score for winner under reference. Shape (B,)
        reference_loser_scores: Improvement score for loser under reference. Shape (B,)
        beta: Preference sharpness (inverse temperature).
        gamma: Hölder order parameter (for h_dpo, r_h_dpo).
        method: One of 'h_dpo', 'r_h_dpo'.
        label_smoothing: Label noise robustness.
        reduction: "mean" (default) or "none" for per-sample losses.
        apply_T: If True (default), multiply margin by T (diffusion horizon) to use
            the paper's σ-arg scale β·T·g_θ(t) (material_dpo.tex line 316-321).
            apply_T=False reverts to the historical v1.2-diag-log scale β·margin.
        T: Diffusion horizon (timesteps); used only when apply_T=True. Default 1000
            (DiffCSP's standard schedule). Training overrides this with the model's
            actual beta_scheduler.timesteps when --apply_T is set.
        per_step_norm: Per-step margin normalization mode (Phase 3.0).
            "none" = current behavior (byte-identical, default).
            "batch" = divide margin by batch-std (Variant A).
            "schedule" = divide by sqrt(sigma_t^2 + eps) (Variant B, paper-faithful).
                Requires sigma_t to be provided. scale is a scalar (mean over batch)
                when sigma_t has shape (B,), or a scalar when sigma_t is a 0-d tensor.
        per_step_norm_eps: ε_floor for per_step_norm to prevent division by zero.
            Only active when per_step_norm != "none". Default 1e-3.
        sigma_t: Noise standard deviation at the sampled timestep(s). Required when
            per_step_norm='schedule'. Shape: scalar or (B,). Computed by the caller
            as sqrt(1 - alphas_cumprod[t]) from the beta_scheduler. When mc_t_samples=1
            (production default for Phase 3.0 Variant B), this is a scalar mean.

    Returns:
        loss: Scalar loss (or per-sample if reduction="none").
        metrics: Monitoring dict.
    """
    # Log-ratio margin
    pi_logratios = policy_winner_scores - policy_loser_scores
    ref_logratios = reference_winner_scores - reference_loser_scores
    margin = pi_logratios - ref_logratios

    # Per-step margin normalization (Phase 3.0)
    if per_step_norm == "batch":
        # Variant A: batch-std normalization
        scale = margin.std().clamp_min(per_step_norm_eps)
        margin = margin / scale
    elif per_step_norm == "schedule":
        # Variant B: schedule-relative normalization (paper-faithful, Phase 3.0)
        if sigma_t is None:
            raise ValueError(
                "per_step_norm='schedule' requires sigma_t to be provided. "
                "sigma_t = sqrt(1 - alphas_cumprod[t]) must be threaded from "
                "DPODiffusionWrapper.compute_paired_loss into loss_kwargs."
            )
        # sigma_t may be scalar or (B,); use mean for a single per-batch scale
        sigma_t_scalar = sigma_t.mean() if sigma_t.numel() > 1 else sigma_t
        scale = (sigma_t_scalar ** 2 + per_step_norm_eps) ** 0.5
        scale = scale.clamp_min(per_step_norm_eps)
        margin = margin / scale
    # per_step_norm == "none": no change (byte-identical to current behavior)

    # σ-arg: β·margin (default) or β·T·margin (paper-faithful, Phase 1.3)
    if apply_T:
        if T is None:
            raise ValueError("apply_T=True but T not provided to holder_dpo_loss")
        sigma_scale = beta * T
    else:
        sigma_scale = beta
    sigma_arg = sigma_scale * margin

    if method == "h_dpo":
        losses = holder_loss(sigma_arg, gamma)
    elif method == "r_h_dpo":
        losses = holder_loss_stable(sigma_arg, gamma)
    else:
        raise ValueError(f"Unknown method: {method}. Use h_dpo or r_h_dpo.")

    loss = losses if reduction == "none" else losses.mean()

    # Monitoring.
    # NOTE (scale): see standard_dpo_loss — `chosen/rejected_reward_mean` stay on
    # the β scale for continuity with historical logs; the loss itself operates on
    # β·T (apply_T=True). The `*_sigma_scale` keys report the σ-arg scale.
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
            scale.item() if per_step_norm == "batch"
            else (scale.mean().item() if per_step_norm == "schedule" else 1.0)
        ),
    }

    return loss, metrics


def estimate_contamination_ratio(
    scores: torch.Tensor, gamma: float = 2.0, eps: float = 1e-10
) -> float:
    """Estimate contamination ratio ε̂ via the ideal-separation limit.

    Reference: SCIGEN+ material_dpo.tex, Proposition (Bounded empirical estimator
    and ideal-separation sanity check), Eq. (ideal_separation_xi).
          material_dpo.tex, Section "Estimating the outlier proportion".

    The proposition proves that when M out of N pairs are outliers with
    p_i = σ(u_θ(s_i)) → 0 (model strongly disagrees with label) and clean pairs
    have p_i → 1, the normalized estimator recovers ε̂ = M/N exactly.

    In the ideal-separation limit, p_i < 0.5 ↔ u_θ(s_i) < 0 ↔ β·margin < 0,
    so the contamination estimate reduces to the fraction of pairs where the
    model currently disagrees with the provided preference label:

        ε̂ = |{i : β·g_θ(t) < 0}| / N

    This is distinct from the reference code (HolderDPO/utils/evals.py), which
    uses a soft moment-ratio with normalized p̄_i = σ_i / Σ_j σ_j. Both formulas
    agree in the ideal-separation limit; this version is simpler, bounded by
    construction, and has no free sensitivity to the scale of σ values.

    Note (C6): when per-channel scores are available, prefer lattice+type only
    for ε̂ on coord-heavy or low-AUC properties (coord uses score matching, not
    ε-MSE, so its contribution is not an exact log-likelihood ratio).

    Note: γ is unused here (kept for API compatibility with the moment-ratio
    variants in recompute_epsilon_hat.py).

    Args:
        scores: β·margin values for all training pairs. Shape (N,).
        gamma: Unused (API compatibility).
        eps: Unused (API compatibility).

    Returns:
        epsilon_hat: Estimated contamination ratio in [0, 1).
    """
    return (scores < 0).float().mean().item()


def estimate_contamination_ratio_paper(
    scores: torch.Tensor, gamma: float = 2.0, eps: float = 1e-12
) -> float:
    """Estimate contamination ratio epsilon_hat via the paper's normalized moment-ratio.

    Implements material_dpo.tex lines 876-900 (label eq:xi_hat_normalized):
        p_bar_i = sigma(score_i) / sum_j sigma(score_j)
        xi_hat = (1/N) * sum_i p_bar_i^gamma / sum_i p_bar_i^(1+gamma)
        epsilon_hat = 1 - xi_hat

    This is the paper-faithful complement to estimate_contamination_ratio (which
    uses the hard-indicator (scores<0).mean()). The two should agree in the
    ideal-separation limit (p_i in {0, 1}) and diverge when p_i clusters near 0.5.

    Note (C6): when per-channel scores are available, prefer lattice+type only
    for ε̂ on coord-heavy or low-AUC properties (coord uses score matching, not
    ε-MSE, so its contribution is not an exact log-likelihood ratio).

    Args:
        scores: beta*margin values for all training pairs. Shape (N,).
        gamma: Holder exponent. Active in this estimator (unlike the hard-indicator
            version which ignores gamma).
        eps: Small numerical floor to avoid 0/0.

    Returns:
        epsilon_hat_paper: Estimated contamination ratio in [0, 1].
    """
    p_i = torch.sigmoid(scores)
    p_sum = p_i.sum().clamp_min(eps)
    p_bar = p_i / p_sum
    num = (p_bar ** gamma).sum()
    den = (p_bar ** (1.0 + gamma)).sum().clamp_min(eps)
    N = float(scores.numel())
    xi_hat = (num / den) / N
    epsilon_hat_paper = 1.0 - xi_hat.item()
    # Clip to [0, 1] for numerical safety; the paper proves xi_hat in (0, 1] but
    # finite-precision arithmetic can drift slightly outside.
    return float(max(0.0, min(1.0, epsilon_hat_paper)))


def identify_mislabels(
    scores: torch.Tensor, epsilon_hat: float
) -> torch.Tensor:
    """Identify predicted mislabelled pairs using clean-data likelihood.

    Sorts pairs ascending by σ(β·margin) and returns the indices of the
    ⌊N·ε̂⌋ lowest-scoring pairs as predicted mislabels (Algorithm 1).

    Args:
        scores: β·margin values for all training pairs. Shape (N,).
        epsilon_hat: Estimated contamination ratio from estimate_contamination_ratio.

    Returns:
        predicted_mislabel_indices: LongTensor of predicted mislabel indices,
            sorted ascending by score (lowest = most likely flipped).
    """
    n_predict = int(len(scores) * epsilon_hat)
    if n_predict == 0:
        return torch.zeros(0, dtype=torch.long)
    sorted_indices = torch.argsort(torch.sigmoid(scores))   # ascending: lowest first
    return sorted_indices[:n_predict]
