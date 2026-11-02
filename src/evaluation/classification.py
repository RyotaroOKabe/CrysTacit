"""Dependency-light binary-classification metrics for mislabel detection.

Used by the two-model filter/generator strategy
() to score a Hölder filter model's
predicted mislabels against the known baked ``contamination.flipped_indices`` ground truth.

**No scipy / sklearn dependency** — AUC is the rank-based Mann-Whitney U with mid-rank tie
handling; the rest are pure counting. Matches the no-external-stats style of
``src/evaluation/stats.py``.

Convention: ``mislabel_scores`` is "higher = more likely flipped". The filter produces
σ-arg ``s_i = β·g_θ(i)`` where *lower* means more likely flipped, so callers pass ``-s_i``.
``true_mask`` is a boolean array, True where the pair is actually flipped.
"""
import numpy as np


def _as_bool_array(mask) -> np.ndarray:
    arr = np.asarray(mask)
    return arr.astype(bool)


def binary_classification_metrics(pred_mask, true_mask) -> dict:
    """Precision / recall / F1 / accuracy and the confusion matrix.

    Args:
        pred_mask: Boolean array (True = predicted mislabeled).
        true_mask: Boolean array (True = actually flipped).

    Returns:
        Dict with precision, recall, f1, accuracy, tp, fp, fn, tn, n_pred_pos, n_true_pos, n.
    """
    pred = _as_bool_array(pred_mask)
    true = _as_bool_array(true_mask)
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs true {true.shape}")

    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    tn = int(np.sum(~pred & ~true))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)
    accuracy = (tp + tn) / pred.size if pred.size > 0 else 0.0

    return {
        "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_pred_pos": tp + fp, "n_true_pos": tp + fn, "n": int(pred.size),
    }


def roc_auc(mislabel_scores, true_mask) -> float:
    """Rank-based ROC AUC (Mann-Whitney U), mid-ranks for ties; no sklearn/scipy.

    AUC = U / (n_pos * n_neg) where U = R_pos - n_pos*(n_pos+1)/2 and R_pos is the sum of the
    (mid-)ranks of the positive (flipped) scores. Returns nan if either class is empty.

    Args:
        mislabel_scores: Array of scores, higher = more likely flipped (pass ``-s_i``).
        true_mask: Boolean array, True where actually flipped.
    """
    scores = np.asarray(mislabel_scores, dtype=float)
    true = _as_bool_array(true_mask)
    n_pos = int(true.sum())
    n_neg = int((~true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        # ranks are 1-based; average rank for the tie block [i, j]
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1

    r_pos = ranks[true].sum()
    u = r_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def pr_auc(mislabel_scores, true_mask) -> float:
    """Average precision (area under the precision-recall curve); no sklearn/scipy.

    AP = mean over the positive examples of precision@rank(positive), with the scores
    sorted descending (higher = more likely flipped). The random-classifier baseline is
    the positive prevalence n_pos/n (NOT 0.5), which is why PR-AUC is preferred over
    ROC AUC under the 1:19 class imbalance of a 5% flip rate. Ties are broken by stable
    (mergesort) order — deterministic, matching precision_recall_at_k. Returns nan if
    there are no positives.

    Args:
        mislabel_scores: Array of scores, higher = more likely flipped (pass ``-s_i``).
        true_mask: Boolean array, True where actually flipped.
    """
    scores = np.asarray(mislabel_scores, dtype=float)
    true = _as_bool_array(true_mask)
    n_pos = int(true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")[::-1]
    hits = true[order].astype(float)
    cum_hits = np.cumsum(hits)
    ranks = np.arange(1, len(scores) + 1, dtype=float)
    precision_at_rank = cum_hits / ranks
    return float((precision_at_rank * hits).sum() / n_pos)


def precision_recall_at_k(mislabel_scores, true_mask, k: int) -> dict:
    """Precision@k / recall@k for the top-k highest mislabel_scores.

    k is typically ``floor(N·ε̂)`` (the filter's predicted count) or ``N·true_ε`` (oracle
    cutoff). Returns precision_at_k, recall_at_k, k, n_true_pos.
    """
    scores = np.asarray(mislabel_scores, dtype=float)
    true = _as_bool_array(true_mask)
    n_true_pos = int(true.sum())
    k = int(max(0, min(k, len(scores))))
    if k == 0:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "k": 0, "n_true_pos": n_true_pos}
    topk = np.argsort(scores, kind="mergesort")[::-1][:k]
    hits = int(true[topk].sum())
    precision = hits / k
    recall = hits / n_true_pos if n_true_pos > 0 else 0.0
    return {"precision_at_k": precision, "recall_at_k": recall, "k": k,
            "n_true_pos": n_true_pos}
