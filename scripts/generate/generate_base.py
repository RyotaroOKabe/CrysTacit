"""Paired A-column unconstrained generation (shared-prior, index-preserving).

Generates from MULTIPLE A-column model variants in a single process, all sharing
the same stochastic priors (initial noise + per-step noise) by:
  1. Building the DeNovoSampleDataset ONCE (fixes N sequence).
  2. Reseeding the RNG to the same state immediately before each model's generation
     pass, so every model sees identical randn draws regardless of weight differences.

CIFs are saved BY ATTEMPT INDEX (0000.cif = attempt 0, not "first valid"), so
indices with gaps correspond to invalid attempts.  Comparing two models at the
same index is therefore a paired comparison over identical stochastic inputs.

Output layout::

    <out_root>/
        conditions.json           — shared-prior metadata (seed, N, num_atoms_per_index)
        <label>/
            manifest.json         — per-model metadata + per-index validity table
            0003.cif              — example: attempt 3 was valid
            0007.cif
            ...


Usage::

    python scripts/gen_paired_unconstrained.py \\
        --out_root results/2026-06-16_flatness_gen_paired/A_unconstrained \\
        --num_total 200 --seed 42

    # Override models (space-separated label:ckpt pairs; ckpt NONE = baseline):
    python scripts/gen_paired_unconstrained.py \\
        --out_root results/2026-06-16_flatness_gen_paired/A_unconstrained \\
        --models "a0:NONE a1_std:checkpoints/flatness_a1_std/denovo_standard_dpo_flatness/best_model.pt"
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# A-column 9D cspnet hits CUBLAS_STATUS_INVALID_VALUE on cublasSgemmStridedBatched
# under torch 2.10.0+cu128 on Perlmutter A100s.  Force the cuBLASLt backend.
if torch.cuda.is_available():
    torch.backends.cuda.preferred_blas_library("cublaslt")

# ── sys.path bootstrap ────────────────────────────────────────────────────────
# This script lives at scripts/generate/; project root is two levels up.
_script_dir = Path(__file__).resolve().parent
_project_root = _script_dir.parents[1]   # scripts/generate/ -> project root
_src_dir = _project_root / "src"
sys.path.insert(0, str(_src_dir))

from dpo.generation.generate_structures import (  # noqa: E402
    DeNovoSampleDataset,
    generate_diffusion,
    load_model,
)
from dpo.utils.structure_utils import batched_tensors_to_pymatgen, is_scorable  # noqa: E402
from torch_geometric.data import DataLoader  # noqa: E402

logger = logging.getLogger(__name__)

# ── defaults ──────────────────────────────────────────────────────────────────
_DEFAULT_MODEL_PATH = "hydra_outputs/singlerun/2026-03-19/denovo_baseline"
_DEFAULT_MODELS = (
    "a0:NONE"
    " a1_std:checkpoints/flatness_a1_std/denovo_standard_dpo_flatness/best_model.pt"
    " a1_hld15:checkpoints/flatness_a1_hld15/denovo_holder_dpo_flatness/best_model.pt"
    " a1_hld20:checkpoints/flatness_a1_hld20/denovo_holder_dpo_flatness/best_model.pt"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paired A-column generation: all model variants share identical "
            "stochastic inputs (reseed-per-model + shared dataset). "
            "CIFs are saved by attempt index for paired win-rate computation."
        )
    )
    parser.add_argument(
        "--model_path",
        default=_DEFAULT_MODEL_PATH,
        help="Path to Hydra output dir (base DiffCSP model). Default: %(default)s",
    )
    parser.add_argument(
        "--num_total",
        type=int,
        default=200,
        help="Number of attempts (== indices) per model. Default: %(default)s",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=50,
        help="Diffusion batch size. Default: %(default)s",
    )
    parser.add_argument(
        "--step_lr",
        type=float,
        default=5e-6,
        help="Step LR for diffusion sampling. Default: %(default)s",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed (shared across all models). Default: %(default)s",
    )
    parser.add_argument(
        "--out_root",
        required=True,
        help="Root output directory; per-model subdirs created under here.",
    )
    parser.add_argument(
        "--models",
        default=_DEFAULT_MODELS,
        help=(
            'Space-separated label:ckpt pairs. '
            'Use ckpt "NONE" for the unmodified baseline. '
            "Default includes a0, a1_std, a1_hld15, a1_hld20."
        ),
    )
    return parser.parse_args()


def _load_dpo_weights(model: torch.nn.Module, dpo_checkpoint: str) -> None:
    """Overlay DPO-finetuned weights onto an already-instantiated base model.

    DPO checkpoints store model weights under the key 'model_state_dict' (or
    'state_dict' as a fallback), matching the convention used by train_dpo.py.

    Args:
        model: Instantiated base DiffCSP model (weights will be modified in-place).
        dpo_checkpoint: Path to the DPO .pt checkpoint file.
    """
    ckpt = torch.load(dpo_checkpoint, map_location="cpu", weights_only=False)
    if "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        logger.warning(
            "DPO checkpoint missing keys (%d): %s ...", len(missing), missing[:3]
        )
    if unexpected:
        logger.warning(
            "DPO checkpoint unexpected keys (%d): %s ...", len(unexpected), unexpected[:3]
        )
    logger.info("Loaded DPO weights from %s", dpo_checkpoint)


def _parse_models(models_str: str) -> list[tuple[str, str]]:
    """Parse space-separated 'label:ckpt' tokens into a list of (label, ckpt) tuples.

    Args:
        models_str: String of space-separated 'label:ckpt' pairs.

    Returns:
        List of (label, ckpt_path_or_NONE) tuples in the order given.
    """
    entries = []
    for token in models_str.strip().split():
        if ":" not in token:
            raise ValueError(
                f"Invalid --models token {token!r}; expected 'label:ckpt' format."
            )
        label, ckpt = token.split(":", 1)
        entries.append((label, ckpt))
    return entries


def _run_one_model(
    label: str,
    ckpt: str,
    model_path: str,
    loader: DataLoader,
    num_total: int,
    seed: int,
    step_lr: float,
    device: torch.device,
    out_root: Path,
) -> dict:
    """Load one model variant, reseed, generate, and save CIFs by attempt index.

    Args:
        label: Model label string (used as subdirectory name and manifest key).
        ckpt: Path to DPO .pt checkpoint, or the string ``"NONE"`` for baseline.
        model_path: Hydra run directory for the base model architecture.
        loader: Pre-built DataLoader (shared across all models).
        num_total: Total number of attempts (== length of structs list).
        seed: RNG seed; applied immediately before generation.
        step_lr: Step LR for diffusion sampling.
        device: Torch device to run on.
        out_root: Root output directory; this function creates ``out_root/<label>/``.

    Returns:
        Summary dict with keys ``label``, ``num_valid``, and ``num_total``.
    """
    out_dir = out_root / label
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fresh model load to avoid any residual DPO weights from a previous iteration.
    logger.info("[%s] Loading base model from %s", label, model_path)
    model, _cfg = load_model(model_path)

    if ckpt != "NONE":
        logger.info("[%s] Overlaying DPO weights from %s", label, ckpt)
        _load_dpo_weights(model, ckpt)
    else:
        logger.info("[%s] Using baseline weights (no DPO overlay).", label)

    model.to(device).eval()

    # ── RESEED immediately before generation ─────────────────────────────────
    # This ensures all models see identical initial noise + per-step noise,
    # regardless of how many extra RNG calls the weight-loading code made.
    torch.manual_seed(seed)
    np.random.seed(seed)
    logger.info("[%s] RNG reseeded to %d; starting generation.", label, seed)

    with torch.no_grad():
        frac_coords, atom_types, _lattices, lengths, angles, num_atoms = (
            generate_diffusion(loader, model, step_lr=step_lr)
        )

    structs = batched_tensors_to_pymatgen(
        frac_coords, atom_types, lengths, angles, num_atoms
    )

    if len(structs) != num_total:
        logger.warning(
            "[%s] Expected %d structures from generate_diffusion, got %d.",
            label, num_total, len(structs),
        )

    # ── Save CIFs by attempt index (gap-preserving) ──────────────────────────
    valid_indices: list[int] = []
    per_index: list[dict] = []

    for i, s in enumerate(structs):
        if s is not None and is_scorable(s):
            cif_name = f"{i:04d}.cif"
            cif_path = out_dir / cif_name
            try:
                s.to(fmt="cif", filename=str(cif_path))
                valid_indices.append(i)
                per_index.append(
                    {
                        "index": i,
                        "valid": True,
                        "num_atoms": len(s),
                        "cif": cif_name,
                    }
                )
            except Exception as exc:
                logger.warning(
                    "[%s] CIF write failed at index %d: %s", label, i, exc
                )
                per_index.append(
                    {"index": i, "valid": False, "num_atoms": None, "cif": None}
                )
        else:
            per_index.append(
                {"index": i, "valid": False, "num_atoms": None, "cif": None}
            )

    num_valid = len(valid_indices)
    logger.info("[%s] valid %d / %d", label, num_valid, num_total)

    # ── Write manifest ────────────────────────────────────────────────────────
    manifest = {
        "label": label,
        "model_path": str(Path(model_path).resolve()),
        "dpo_checkpoint": str(Path(ckpt).resolve()) if ckpt != "NONE" else None,
        "num_total": num_total,
        "num_valid": num_valid,
        "valid_indices": sorted(valid_indices),
        "seed": seed,
        "per_index": per_index,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("[%s] Manifest written to %s", label, manifest_path)

    return {"label": label, "num_valid": num_valid, "num_total": num_total}


def main() -> None:
    """Entry point: parse args, build shared dataset, iterate over model variants."""
    args = _parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logger.info("Output root: %s", out_root.resolve())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    model_entries = _parse_models(args.models)
    logger.info(
        "Models to generate: %s",
        [label for label, _ in model_entries],
    )

    # ── Global seed + shared dataset ─────────────────────────────────────────
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    logger.info(
        "Building shared DeNovoSampleDataset (num_total=%d, seed=%d).",
        args.num_total, args.seed,
    )
    dataset = DeNovoSampleDataset(args.num_total)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Record N sequence (num_atoms per attempt index) for the conditions file.
    num_atoms_per_index: list[int] = [int(x) for x in dataset.num_atoms]  # type: ignore[attr-defined]

    # ── Write conditions.json before any generation ───────────────────────────
    conditions = {
        "seed": args.seed,
        "num_total": args.num_total,
        "num_atoms_per_index": num_atoms_per_index,
        "note": (
            "Shared priors across all A-column models in this experiment. "
            "Each model is seeded identically before its generation pass so that "
            "initial noise and per-step noise are identical weight-independent. "
            "Pair win-rate over indices that are valid in BOTH models being compared."
        ),
    }
    conditions_path = out_root / "conditions.json"
    conditions_path.write_text(json.dumps(conditions, indent=2))
    logger.info("Conditions written to %s", conditions_path)

    # ── Per-model generation ──────────────────────────────────────────────────
    summaries: list[dict] = []
    for label, ckpt in model_entries:
        summary = _run_one_model(
            label=label,
            ckpt=ckpt,
            model_path=args.model_path,
            loader=loader,
            num_total=args.num_total,
            seed=args.seed,
            step_lr=args.step_lr,
            device=device,
            out_root=out_root,
        )
        summaries.append(summary)

    # ── Final summary table ───────────────────────────────────────────────────
    print("\n=== Paired A-column generation summary ===")
    print(f"{'Label':<16} {'Valid':>6} / {'Total':>6}   {'Rate':>7}")
    print("-" * 44)
    for s in summaries:
        rate = s["num_valid"] / s["num_total"] if s["num_total"] > 0 else 0.0
        print(
            f"{s['label']:<16} {s['num_valid']:>6} / {s['num_total']:>6}   {rate:>6.1%}"
        )
    print(f"\nOutput root: {out_root.resolve()}")


if __name__ == "__main__":
    main()
