"""Classify preference pairs as clean vs mislabeled from filter scores.

Pure composition of the existing estimators in ``dpo.losses.holder_dpo``
(``estimate_contamination_ratio``, ``estimate_contamination_ratio_paper``,
``identify_mislabels``) — no new math. See

"""
import torch

from dpo.losses.holder_dpo import (
    estimate_contamination_ratio,
    estimate_contamination_ratio_paper,
    identify_mislabels,
)


def classify_mislabels(
    scores: torch.Tensor,
    *,
    epsilon_hat: float | None = None,
    gamma: float = 2.0,
) -> dict:
    """Predict which pairs are mislabeled from σ-arg scores.

    The predicted set is the ``floor(N·ε̂)`` lowest-margin pairs (``identify_mislabels``):
    the pairs the model most disagrees with.

    Args:
        scores: σ-arg per pair (s_i = β·g_θ), shape (N,). From ``score_pairs``.
        epsilon_hat: Contamination fraction to threshold at. ``None`` → estimate via
            ``estimate_contamination_ratio(scores, gamma)`` (hard-indicator). Pass the true
            flip rate to evaluate the *oracle* cutoff.
        gamma: Hölder exponent (only used by the paper moment-ratio estimate).

    Returns:
        Dict with ``epsilon_hat`` (used), ``epsilon_hat_hard``, ``epsilon_hat_paper``,
        ``predicted_indices`` (LongTensor, ascending by score), ``predicted_mask``
        (BoolTensor, shape (N,)).
    """
    scores = torch.as_tensor(scores, dtype=torch.float)
    eps_hard = estimate_contamination_ratio(scores, gamma)
    eps_paper = estimate_contamination_ratio_paper(scores, gamma)
    eps_used = eps_hard if epsilon_hat is None else float(epsilon_hat)

    predicted_indices = identify_mislabels(scores, eps_used)
    predicted_mask = torch.zeros(len(scores), dtype=torch.bool)
    predicted_mask[predicted_indices] = True

    return {
        "epsilon_hat": eps_used,
        "epsilon_hat_hard": eps_hard,
        "epsilon_hat_paper": eps_paper,
        "predicted_indices": predicted_indices,
        "predicted_mask": predicted_mask,
    }
