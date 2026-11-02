"""Case (i) contaminated-dataset baker.

Produces a *reproducible, inspectable* contaminated preference dataset by baking label
flips into a ``.pt`` file at construction time, rather than flipping in memory at training
time (the historical Case (iii) ephemeral path in ``train_dpo``).

Rationale (, 9 and
):

- The contaminated set ``S`` becomes a fixed property of the *dataset*, so every run sees the
  same wrong labels and results are comparable across runs and seeds.
- SFT must never train on contaminated winners, so the baker emits **two** files (Section 9,
  Option A): a clean copy (for SFT) and a contaminated copy (for DPO).

Only the *train* split should be contaminated; the validation split stays clean and shared so
Win Rate stays honest.

CLI::

    python -m dpo.preference.contaminate \
        --clean_pt data/preference_pairs/train_denovo_magmom.pt \
        --out_dir  data/preference_pairs/contaminated \
        --flip_rate 0.2 --seed 42
"""
import argparse
import logging
from pathlib import Path

import torch

from dpo.preference.pairing_strategies import inject_label_noise

logger = logging.getLogger(__name__)


def _default_tag(flip_rate: float) -> str:
    """``0.2`` -> ``"flip20"`` (two-digit percent)."""
    return f"flip{int(round(flip_rate * 100)):02d}"


def bake_contaminated_split(
    clean_pt_path: str | Path,
    out_dir: str | Path,
    flip_rate: float,
    *,
    seed: int = 42,
    tag: str | None = None,
    overwrite: bool = False,
) -> dict:
    """Bake a Case (i) contaminated split from a clean preference-pair ``.pt``.

    Writes two files into ``out_dir``:

    - ``<stem>.pt``        — clean re-save (pairs unchanged) with
      ``contamination = {"flip_rate": 0.0}``. SFT trains on this.
    - ``<stem>_<tag>.pt``  — contaminated copy (flipped pairs) with full contamination
      metadata. DPO trains on this.

    The contaminated file dict is::

        {"pairs": noisy_pairs, "mode": ..., "property": ...,
         "contamination": {"flip_rate": flip_rate, "seed": seed,
                           "flipped_indices": [...], "n_flipped": M, "n_total": N,
                           "source": str(clean_pt_path)}}

    Args:
        clean_pt_path: Path to a clean ``train_*.pt`` (schema ``{"pairs", "mode", "property"}``).
        out_dir: Directory to write the two output files into (created if missing).
        flip_rate: Fraction of pairs to flip, ``[0.0, 1.0)``.
        seed: RNG seed for the flip (forwarded to ``inject_label_noise``).
        tag: Suffix for the contaminated file; defaults to ``flip{NN}`` from ``flip_rate``.
        overwrite: If False (default), refuse to clobber an existing output file.

    Returns:
        The contamination metadata dict written into the contaminated file.

    Raises:
        FileNotFoundError: If ``clean_pt_path`` does not exist.
        FileExistsError: If an output exists and ``overwrite`` is False.
        ValueError: If the loaded file lacks a ``pairs`` key.
    """
    clean_pt_path = Path(clean_pt_path)
    out_dir = Path(out_dir)
    if not clean_pt_path.exists():
        raise FileNotFoundError(f"clean_pt_path not found: {clean_pt_path}")

    data = torch.load(clean_pt_path, weights_only=False)
    if "pairs" not in data:
        raise ValueError(f"{clean_pt_path} has no 'pairs' key (got {list(data)}).")

    pairs = data["pairs"]
    mode = data.get("mode", "unknown")
    property_name = data.get("property", "unknown")
    n_total = len(pairs)

    noisy_pairs, flipped_indices = inject_label_noise(pairs, flip_rate, seed=seed)

    tag = tag or _default_tag(flip_rate)
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_out = out_dir / f"{clean_pt_path.stem}.pt"
    noisy_out = out_dir / f"{clean_pt_path.stem}_{tag}.pt"
    for path in (clean_out, noisy_out):
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists; pass overwrite=True to replace.")

    contamination = {
        "flip_rate": float(flip_rate),
        "seed": int(seed),
        "flipped_indices": flipped_indices,
        "n_flipped": len(flipped_indices),
        "n_total": n_total,
        "source": str(clean_pt_path),
    }

    # Clean copy for SFT (pairs untouched; flip_rate=0.0 sentinel).
    torch.save(
        {"pairs": pairs, "mode": mode, "property": property_name,
         "contamination": {"flip_rate": 0.0}},
        clean_out,
    )
    # Contaminated copy for DPO.
    torch.save(
        {"pairs": noisy_pairs, "mode": mode, "property": property_name,
         "contamination": contamination},
        noisy_out,
    )

    logger.info("Wrote clean split:        %s", clean_out.resolve())
    logger.info("Wrote contaminated split: %s (%d/%d flipped)",
                noisy_out.resolve(), len(flipped_indices), n_total)
    print(f"clean      -> {clean_out.resolve()}")
    print(f"contaminated -> {noisy_out.resolve()} "
          f"({len(flipped_indices)}/{n_total} flipped, flip_rate={flip_rate})")
    return contamination


def main() -> None:
    """CLI entrypoint: bake a contaminated split from a clean ``.pt``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Bake a Case (i) contaminated preference dataset (clean + noisy .pt)."
    )
    parser.add_argument("--clean_pt", required=True,
                        help="Path to a clean train_*.pt preference-pair file.")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for <stem>.pt and <stem>_<tag>.pt.")
    parser.add_argument("--flip_rate", type=float, required=True,
                        help="Fraction of pairs to flip, in [0.0, 1.0).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None,
                        help="Suffix for the contaminated file (default: flip{NN}).")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    bake_contaminated_split(
        args.clean_pt, args.out_dir, args.flip_rate,
        seed=args.seed, tag=args.tag, overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
