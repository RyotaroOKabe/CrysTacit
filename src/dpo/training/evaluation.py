"""Win-rate evaluation and contamination-ratio estimation for DPO training."""
import gc
import json
import time
import torch
import numpy as np
import wandb
from pathlib import Path

from dpo.training.model_utils import load_diffcsp_model
from dpo.training.io_utils import _robust_write
from dpo.utils.relaxation_utils import relax_structures
from dpo.utils.structure_utils import get_failure_counts, reset_failure_counts


def evaluate_win_rate(
    policy_model,
    baseline_model_path,
    mode,
    eval_property,
    num_samples=500,
    step_lr=5e-6,
    seed=42,
    baseline_pool=None,
    relax_eval=False,
):
    """Generate structures from policy model and compute Win Rate vs baseline.

    Args:
        policy_model: The DPO-finetuned model (on GPU).
        baseline_model_path: Path to baseline Hydra output dir.
        mode: 'denovo' or 'csp'.
        eval_property: 'magmom' or 'energy'.
        num_samples: Number of structures to generate per model.
        step_lr: Diffusion sampling step size.
        seed: Random seed for generation.
        baseline_pool: Pre-computed baseline (structures, scores) to reuse.
        relax_eval: If True, relax generated structures with CHGNet
            StructOptimizer before scoring. Eliminates train/eval mismatch
            when pairs were built from relaxed structures. Adds ~1 s/structure.

    Returns:
        win_rate: float, fraction of pairs where DPO wins.
        stats: dict with detailed statistics.
        baseline_pool: tuple of (structures, scores) for reuse.
    """
    from dpo.generation.generate_structures import (
        DeNovoSampleDataset, CSPSampleDataset, generate_diffusion,
    )
    from evaluation.win_rate import (
        structures_to_pymatgen, score_structures, compute_win_rate,
    )
    from torch_geometric.data import DataLoader as PyGDL

    device = next(policy_model.parameters()).device

    # --- Generate from DPO model ---
    torch.manual_seed(seed)
    np.random.seed(seed)

    policy_model.eval()
    if mode == "denovo":
        dataset = DeNovoSampleDataset(num_samples)
    else:
        dataset = CSPSampleDataset("data/pretrain/mp_20/test_sym.pt", 1)
    loader = PyGDL(dataset, batch_size=min(250, num_samples))

    t0 = time.time()
    with torch.no_grad():
        fc, at, lat, ln, an, na = generate_diffusion(loader, policy_model, step_lr)
    gen_time = time.time() - t0

    # Move policy and generated tensors off GPU for CHGNet scoring
    policy_model.cpu()
    fc, at, lat, ln, an, na = (
        t.cpu() if hasattr(t, 'cpu') else t
        for t in (fc, at, lat, ln, an, na)
    )
    torch.cuda.empty_cache()

    from dpo.utils.structure_utils import get_failure_counts, reset_failure_counts
    reset_failure_counts()  # reset counters before DPO generation
    dpo_structures = structures_to_pymatgen(fc, at, ln, an, na)
    fc_dpo = get_failure_counts()
    n_valid = sum(1 for s in dpo_structures if s is not None)
    n_total = len(dpo_structures)
    if sum(fc_dpo.values()) > 0:
        print(f"  Validity failures (DPO): {fc_dpo}")
    print(f"  Validity: {n_valid}/{n_total} structures valid "
          f"({100 * n_valid / max(1, n_total):.1f}%, gen={gen_time:.0f}s)")

    # --- Baseline pool (generate once, reuse) ---
    if baseline_pool is None:
        print(f"    Generating baseline pool ({num_samples} structures)...")
        baseline_model, _ = load_diffcsp_model(baseline_model_path)
        baseline_model.to(device).eval()

        torch.manual_seed(seed)
        np.random.seed(seed)

        if mode == "denovo":
            bl_dataset = DeNovoSampleDataset(num_samples)
        else:
            bl_dataset = CSPSampleDataset("data/pretrain/mp_20/test_sym.pt", 1)
        bl_loader = PyGDL(bl_dataset, batch_size=min(250, num_samples))

        with torch.no_grad():
            bl_fc, bl_at, bl_lat, bl_ln, bl_an, bl_na = generate_diffusion(
                bl_loader, baseline_model, step_lr
            )

        baseline_model.cpu()
        bl_fc, bl_at, bl_lat, bl_ln, bl_an, bl_na = (
            t.cpu() if hasattr(t, 'cpu') else t
            for t in (bl_fc, bl_at, bl_lat, bl_ln, bl_an, bl_na)
        )
        del baseline_model
        gc.collect()
        torch.cuda.empty_cache()

        bl_structures = structures_to_pymatgen(bl_fc, bl_at, bl_ln, bl_an, bl_na)
        if relax_eval:
            print(f"    Relaxing baseline pool ({len(bl_structures)} structures)...")
            bl_structures = relax_structures(bl_structures)
        bl_scores = score_structures(bl_structures, property_name=eval_property,
                                      use_subprocess=True)
        baseline_pool = (bl_structures, bl_scores)
    else:
        bl_structures, bl_scores = baseline_pool

    # --- Optionally relax DPO structures before scoring ---
    if relax_eval:
        print(f"    Relaxing DPO pool ({len(dpo_structures)} structures)...")
        dpo_structures = relax_structures(dpo_structures)

    # --- Score DPO structures ---
    dpo_scores = score_structures(dpo_structures, property_name=eval_property,
                                   use_subprocess=True)

    # --- Compute Win Rate ---
    wr, stats = compute_win_rate(dpo_scores, bl_scores)

    # Move policy back to GPU
    policy_model.to(device)

    print(f"    Win Rate ({eval_property}): {wr:.3f} "
          f"({stats.get('valid_pairs', 0)} pairs, "
          f"gen={gen_time:.0f}s)")

    return wr, stats, baseline_pool


@torch.no_grad()
def _collect_train_margins(
    dpo, loader, beta: float, device,
    apply_T: bool = True, T: int | None = None,
) -> torch.Tensor:
    """Collect β·margin (or β·T·margin) for all training pairs (no gradient, eval mode).

    Used to compute contamination ratio ε̂ each epoch for Hölder DPO.
    Runs a fast forward pass over the training set without updating weights.

    improvement_score = ref_error - policy_error (already ref-minus-policy),
    so margin = winner_improvement - loser_improvement mirrors the DPO loss.

    Args:
        dpo: DPODiffusionWrapper.
        loader: Training DataLoader.
        beta: DPO temperature (inverse preference sharpness).
        device: Target device.
        apply_T: If True (default), multiply by T (diffusion horizon) to use the
            paper's σ-arg scale β·T·g_θ. Phase 1.3.
            The default was False until 2026-08-08 — the only `apply_T` default in
            the codebase that was not True — while every caller (scoring.score_pairs,
            diagnostics) passed it explicitly, so no run was ever affected. Aligned
            to True so that a caller which omits it cannot silently get a margin
            1000× off and corrupt ε̂. Pass apply_T=False explicitly to reproduce the
            historical v1.2-diag-log scale (β·margin).
        T: Diffusion horizon. Required when apply_T=True.

    Returns:
        all_margins: 1D tensor of σ-arg values (β·margin or β·T·margin),
            shape (N_train_pairs,).
    """
    dpo.policy.eval()
    all_margins = []
    for winner_batch, loser_batch in loader:
        winner_batch = winner_batch.to(device)
        loser_batch = loser_batch.to(device)
        winner_scores, _ = dpo.compute_improvement_scores(winner_batch)
        loser_scores, _ = dpo.compute_improvement_scores(loser_batch)
        margin = winner_scores - loser_scores
        if apply_T:
            all_margins.append((beta * T * margin).cpu())
        else:
            all_margins.append((beta * margin).cpu())
    dpo.policy.train()
    return torch.cat(all_margins)


def _run_win_rate_eval(
    dpo, model_path, mode, eval_property, eval_num_samples,
    seed, baseline_pool, device, win_rate_history, save_path, epoch,
    relax_eval=False,
):
    """Run Win Rate evaluation and log results.

    Returns:
        Updated baseline_pool (or same if eval failed).
    """
    print(f"\n  --- Win Rate Evaluation (epoch {epoch}) ---")
    try:
        wr, wr_stats, baseline_pool = evaluate_win_rate(
            policy_model=dpo.policy,
            baseline_model_path=model_path,
            mode=mode,
            eval_property=eval_property,
            num_samples=eval_num_samples,
            seed=seed,
            baseline_pool=baseline_pool,
            relax_eval=relax_eval,
        )
        log_entry = {"epoch": epoch, "win_rate": wr if wr is not None else float("nan"), **wr_stats}
        win_rate_history.append(log_entry)
        wandb.log({
            "eval/validity_rate": wr_stats.get("validity_rate", 0),
            "eval/valid_count": wr_stats.get("valid_count", wr_stats.get("valid_pairs", 0)),
            "eval/win_rate": wr,
            "eval/dpo_mean": wr_stats.get("dpo_mean", 0),
            "eval/baseline_mean": wr_stats.get("baseline_mean", 0),
            "epoch": epoch,
        })
        def _dump_wr(tmp):
            with open(tmp, "w") as f:
                json.dump(win_rate_history, f, indent=2)
        _robust_write(save_path / "win_rate_history.json", _dump_wr)
    except Exception as e:
        print(f"  Win Rate eval failed: {e}")
    dpo.policy.to(device).train()
    return baseline_pool
