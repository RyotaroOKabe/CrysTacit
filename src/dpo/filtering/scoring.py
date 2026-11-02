"""Per-pair filter scores (σ-arg = β·g_θ) for mislabel detection.

Reuses ``dpo.training.evaluation._collect_train_margins`` (the same quantity the per-epoch ε̂
diagnostic consumes) over an **unshuffled** loader so scores align to dataset index order.

Sign convention: lower ``s_i`` ⇒ the model assigns higher improvement to the loser ⇒ more
likely the label is flipped. Downstream ranking/AUC use ``-s_i`` as the mislabel score.
"""
import torch
from torch.utils.data import DataLoader

from dpo.preference.dataset import collate_preference_pairs
from dpo.training.evaluation import _collect_train_margins


def score_pairs(
    dpo,
    dataset,
    beta: float,
    *,
    apply_T: bool = True,
    total_T: int = 1000,
    device="cpu",
    mc_samples: int = 1,
    batch_size: int = 32,
    return_variance: bool = False,
):
    """Compute the per-pair σ-arg score s_i = β·g_θ(i) (or β·T·g_θ when apply_T) for all pairs.

    Args:
        dpo: A DPODiffusionWrapper (e.g. from ``load_dpo_checkpoint``).
        dataset: A ``PreferencePairDataset`` (iterated unshuffled, so output index i
            corresponds to ``dataset.pairs[i]``).
        beta: DPO temperature used at filter-training time.
        apply_T: Multiply the margin by ``total_T`` (paper σ-arg scale). Match training.
        total_T: Diffusion horizon; use ``dpo.policy.beta_scheduler.timesteps``.
        device: Target device.
        mc_samples: Number of independent timestep draws to average. ``1`` matches the
            training-time single-draw ε̂; ``>1`` reduces the stochastic-g_θ variance flagged
            in the 2026-05-27 meeting (§3.7), giving a cleaner classification signal.
        batch_size: Loader batch size.
        return_variance: Also return the per-pair sample variance of the single-draw
            margins across the ``mc_samples`` draws (unbiased, ddof=1; zeros when
            ``mc_samples == 1``). Motivation (2026-07-25 K-sensitivity + saturation
            meta-analysis): MC noise is misattributed by the flip channel as label
            noise — at K=1 the flatness benchmark margins are ~85% noise and ε̂
            triples. ``var_i / K`` estimated truth-free per pair enables (i) a
            noise/signal pre-run gate and (ii) heteroskedastic K extrapolation,
            neither of which the mean-only cache supports.

    Returns:
        1D tensor ``(N,)`` of MC-averaged σ-args, aligned to dataset index order.
        If ``return_variance``: tuple ``(margins, var)`` with ``var`` shape ``(N,)``.
    """
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_preference_pairs, num_workers=0,
    )
    k = max(1, mc_samples)
    acc = None
    acc_sq = None
    for _ in range(k):
        margins = _collect_train_margins(
            dpo, loader, beta, device, apply_T=apply_T, T=total_T,
        )
        acc = margins if acc is None else acc + margins
        if return_variance:
            sq = margins * margins
            acc_sq = sq if acc_sq is None else acc_sq + sq
    assert acc is not None  # k >= 1 guarantees at least one draw
    mean = acc / k
    if not return_variance:
        return mean
    if k > 1:
        assert acc_sq is not None
        var = (acc_sq - k * mean * mean) / (k - 1)
        var = var.clamp_min(0.0)  # numerical floor
    else:
        var = torch.zeros_like(mean)
    return mean, var
