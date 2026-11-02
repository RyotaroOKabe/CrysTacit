"""Diagnostic utilities for DPO training.

Contains both active per-epoch diagnostics (log_contamination_diagnostics,
used every epoch for Hölder DPO) and archived helpers preserved for future
debugging sessions (compute_grad_analysis).
"""
import json

import torch
import wandb

from dpo.losses.holder_dpo import (
    estimate_contamination_ratio,
    estimate_contamination_ratio_paper,
)
from dpo.training.evaluation import _collect_train_margins
from dpo.training.io_utils import _robust_write


def compute_grad_analysis(grad_components, loss_fn, loss_kwargs, policy_params):
    """Compute per-channel gradient norms and DPO/SFT gradient alignment.

    Uses torch.autograd.grad with retain_graph=True to measure gradient
    contributions from each channel's DPO loss and from DPO vs SFT.

    Args:
        grad_components: Dict from compute_paired_loss with
            winner_per_channel, loser_per_channel, dpo_loss, sft_loss.
        loss_fn: DPO loss function.
        loss_kwargs: Loss function kwargs (beta, gamma, etc.).
        policy_params: List of policy model parameters.

    Returns:
        Dict of gradient metrics for WandB logging.
    """
    metrics = {}

    # Per-channel DPO gradient norms
    for channel in grad_components["winner_per_channel"]:
        ch_w = grad_components["winner_per_channel"][channel]
        ch_l = grad_components["loser_per_channel"][channel]

        ch_loss, _ = loss_fn(
            policy_winner_scores=ch_w,
            policy_loser_scores=ch_l,
            reference_winner_scores=torch.zeros_like(ch_w),
            reference_loser_scores=torch.zeros_like(ch_l),
            **loss_kwargs,
        )

        ch_grads = torch.autograd.grad(
            ch_loss, policy_params, retain_graph=True, allow_unused=True,
        )
        ch_norm = torch.sqrt(sum(
            g.norm() ** 2 for g in ch_grads if g is not None
        ))
        metrics[f"grad_norm_dpo_{channel}"] = ch_norm.item()

    # DPO vs SFT gradient norms and alignment
    dpo_loss = grad_components["dpo_loss"]
    dpo_grads = torch.autograd.grad(
        dpo_loss, policy_params, retain_graph=True, allow_unused=True,
    )
    dpo_vec = torch.cat([g.flatten() for g in dpo_grads if g is not None])
    metrics["grad_norm_dpo"] = dpo_vec.norm().item()

    sft_loss = grad_components["sft_loss"]
    if sft_loss is not None:
        sft_grads = torch.autograd.grad(
            sft_loss, policy_params, retain_graph=True, allow_unused=True,
        )
        sft_vec = torch.cat([g.flatten() for g in sft_grads if g is not None])
        metrics["grad_norm_sft"] = sft_vec.norm().item()
        metrics["grad_cosine_dpo_sft"] = torch.nn.functional.cosine_similarity(
            dpo_vec.unsqueeze(0), sft_vec.unsqueeze(0),
        ).item()

    return metrics


def _summarize_distribution(values: torch.Tensor) -> dict[str, float]:
    """Return mean/std/percentile summary of a 1D tensor.

    Used by Phase 1.2 sigma_arg_history logging to give a compact distribution
    summary per epoch without saving the full N=5000-element array.
    """
    vals = values.detach().cpu().float()
    if vals.numel() == 0:
        return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0,
                "min": 0.0, "max": 0.0, "n": 0}
    p = torch.quantile(vals, torch.tensor([0.1, 0.5, 0.9]))
    return {
        "mean": float(vals.mean()),
        "std":  float(vals.std()),
        "p10":  float(p[0]),
        "p50":  float(p[1]),
        "p90":  float(p[2]),
        "min":  float(vals.min()),
        "max":  float(vals.max()),
        "n":    int(vals.numel()),
    }


def log_contamination_diagnostics(
    dpo, train_loader, beta, device, apply_T, total_T, gamma, epoch,
    epsilon_hat_history, sigma_arg_history, save_path, eps_hat_path, flip_rate,
):
    """Per-epoch Hölder ε̂ / σ-arg diagnostics (Eq. 11 contamination ratio).

    Collects training margins, estimates the contamination ratio, summarizes
    the σ-arg and Hölder gradient-weight distributions, appends to the two
    history lists (in place), writes the JSON histories, and logs to WandB.
    Call only for Hölder-DPO losses.
    """
    all_margins = _collect_train_margins(
        dpo, train_loader, beta, device,
        apply_T=apply_T, T=total_T,
    )
    eps_hat = estimate_contamination_ratio(all_margins, gamma)
    eps_hat_paper = estimate_contamination_ratio_paper(all_margins, gamma)
    epsilon_hat_history.append({
        "epoch": epoch,
        "epsilon_hat": eps_hat,
        "epsilon_hat_paper": eps_hat_paper,
    })

    # Phase 1.2: per-epoch sigma-arg + Hölder gradient-weight summaries
    sigma_arg = all_margins  # already β·margin (single-t sample per pair)
    sigma_vals = torch.sigmoid(sigma_arg)
    holder_weight = sigma_vals.pow(gamma) * (1.0 - sigma_vals).pow(2.0)

    sigma_arg_summary = _summarize_distribution(sigma_arg)
    holder_weight_summary = _summarize_distribution(holder_weight)

    sigma_arg_history.append({
        "epoch": epoch,
        "sigma_arg": sigma_arg_summary,
        "holder_weight": holder_weight_summary,
        "epsilon_hat_hard": eps_hat,        # cross-link to existing estimators
        "epsilon_hat_paper": eps_hat_paper,
    })

    def _dump_sigma(tmp):
        with open(tmp, "w") as f:
            json.dump(sigma_arg_history, f, indent=2)
    _robust_write(save_path / "sigma_arg_history.json", _dump_sigma)

    wandb.log({
        "train/epsilon_hat": eps_hat,
        "train/epsilon_hat_paper": eps_hat_paper,
        "train/sigma_arg_mean": sigma_arg_summary["mean"],
        "train/sigma_arg_std":  sigma_arg_summary["std"],
        "train/sigma_arg_p90":  sigma_arg_summary["p90"],
        "train/holder_weight_mean": holder_weight_summary["mean"],
        "epoch": epoch,
    })

    def _dump_eps_hat(tmp):
        with open(tmp, "w") as _f:
            json.dump(epsilon_hat_history, _f, indent=2)
    _robust_write(eps_hat_path, _dump_eps_hat)
    print(f"  ε̂={eps_hat:.3f}, ε̂_paper={eps_hat_paper:.3f} "
          f"(true ε={flip_rate:.2f}, apply_T={apply_T})")
    print(f"    σ-arg: mean={sigma_arg_summary['mean']:.3f} std={sigma_arg_summary['std']:.3f} "
          f"|p10={sigma_arg_summary['p10']:.3f} p50={sigma_arg_summary['p50']:.3f} "
          f"p90={sigma_arg_summary['p90']:.3f}|")
