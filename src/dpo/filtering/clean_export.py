"""Export the de-noised dataset the generator trains on.

Given a filter's predicted-mislabel mask over a baked contaminated ``.pt``, write a filtered
``.pt`` for the generator. Two strategies (
§4.5):

- ``drop``    — remove predicted-mislabeled pairs (HH-RLHF-style filter pass; default).
- ``correct`` — un-swap (re-flip) predicted-mislabeled pairs, keep all N pairs.
"""
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def _mask_to_list(mask) -> list[bool]:
    if isinstance(mask, torch.Tensor):
        return mask.bool().tolist()
    return [bool(x) for x in mask]


def export_clean_subset(
    noisy_pt_path: str | Path,
    predicted_mask,
    out_path: str | Path,
    *,
    strategy: str = "drop",
    epsilon_hat: float | None = None,
) -> dict:
    """Write the filtered dataset for generator training.

    Args:
        noisy_pt_path: The baked contaminated ``.pt`` (schema ``{"pairs","mode","property",
            "contamination"}``).
        predicted_mask: Boolean mask / BoolTensor of length N (True = predicted mislabeled).
        out_path: Output ``.pt`` path.
        strategy: ``"drop"`` (default) or ``"correct"``.
        epsilon_hat: Optional ε̂ to record in the metadata.

    Returns:
        The ``filtering`` metadata dict written into the output file.

    Raises:
        ValueError: On unknown strategy or length mismatch.
    """
    noisy_pt_path = Path(noisy_pt_path)
    out_path = Path(out_path)
    data = torch.load(noisy_pt_path, weights_only=False)
    pairs = data["pairs"]
    mask = _mask_to_list(predicted_mask)
    if len(mask) != len(pairs):
        raise ValueError(f"mask length {len(mask)} != n_pairs {len(pairs)}")

    if strategy == "drop":
        kept = [p for p, flagged in zip(pairs, mask) if not flagged]
    elif strategy == "correct":
        kept = []
        for p, flagged in zip(pairs, mask):
            if flagged:
                q = dict(p)
                q["winner_crystal"], q["loser_crystal"] = (
                    p["loser_crystal"], p["winner_crystal"]
                )
                kept.append(q)
            else:
                kept.append(p)
    else:
        raise ValueError(f"Unknown strategy={strategy!r}; use 'drop' or 'correct'.")

    n_flagged = int(sum(mask))
    filtering = {
        "source": str(noisy_pt_path),
        "strategy": strategy,
        "n_in": len(pairs),
        "n_kept": len(kept),
        "n_dropped": len(pairs) - len(kept),
        "n_flagged": n_flagged,
        "epsilon_hat": epsilon_hat,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"pairs": kept, "mode": data.get("mode", "unknown"),
         "property": data.get("property", "unknown"), "filtering": filtering},
        out_path,
    )
    logger.info("Wrote filtered subset: %s (strategy=%s, %d/%d kept)",
                out_path.resolve(), strategy, len(kept), len(pairs))
    print(f"filtered ({strategy}) -> {out_path.resolve()} "
          f"({len(kept)}/{len(pairs)} kept, {n_flagged} flagged)")
    return filtering
