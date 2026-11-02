#!/usr/bin/env python
"""Stage 1 of two-stage DPO: SFT on winner structures only.

Trains the policy model using standard denoising loss on winner structures
from preference pairs. The output checkpoint serves as both the policy
initialization and reference model for Stage 2 (DPO).

Usage:
    python -m dpo.training.train_sft \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --pairs_dir data/preference_pairs/stratified_energy/pairs \
        --mode denovo --property energy \
        --lr 1e-4 --epochs 50 --batch_size 32 \
        --save_dir checkpoints/sft_stage1_energy
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

# A-column 9D cspnet hits CUBLAS_STATUS_INVALID_VALUE on cublasSgemmStridedBatched
# under torch 2.10.0+cu128 on Perlmutter A100s (legacy strided-batched GEMM kernel).
# Forcing the cuBLASLt backend avoids it. Proven for gen/score; applied here so
# A-column SFT (Stage-1) uses the same backend. No-op on the 6D scigen_dpo path.
if torch.cuda.is_available():
    torch.backends.cuda.preferred_blas_library("cublaslt")

import wandb
from torch.utils.data import DataLoader

from dpo.training.model_utils import load_diffcsp_model
from dpo.training.evaluation import evaluate_win_rate
from dpo.preference.dataset import (
    PreferencePairDataset,
    collate_preference_pairs,
)
from dpo.models.dpo_wrapper import DPODiffusionWrapper

logger = logging.getLogger(__name__)


def train_sft(
    model_path: str,
    pairs_dir: str,
    mode: str = "denovo",
    lr: float = 1e-4,
    epochs: int = 50,
    batch_size: int = 32,
    gradient_clip: float = 1.0,
    save_dir: str = "checkpoints/sft_stage1",
    wandb_project: str = "diffcsp-dpo",
    wandb_run_name: str | None = None,
    property_name: str = "energy",
    seed: int = 42,
    eval_every: int = 0,
    eval_schedule: str | None = None,
    eval_num_samples: int = 500,
    eval_property: str | None = None,
    save_every: int = 10,
    resume_from: str | None = None,
    start_epoch: int = 0,
    model_loader=None,
    wrapper_cls=None,
):
    """SFT training on winner structures only (Stage 1 of two-stage DPO).

    Trains the model using standard denoising loss on winner structures.
    Saves checkpoints compatible with Stage 2 DPO loading.

    model_loader / wrapper_cls: optional injection (default None ⇒ byte-identical
        unconstrained behavior: ``load_diffcsp_model`` + ``DPODiffusionWrapper``).
        The SCIGEN+ constrained SFT entry injects ``load_constrained_model`` +
        ``ConstrainedDPODiffusionWrapper`` — REQUIRED for the constrained model, whose
        ``compute_sft_loss`` must score the lattice channel in 6D crys_fam space.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = Path(save_dir) / f"{mode}_sft_{property_name}"
    save_path.mkdir(parents=True, exist_ok=True)

    # Load model (default loader/wrapper = unconstrained; constrained entry injects).
    _model_loader = model_loader or load_diffcsp_model
    _wrapper_cls = wrapper_cls or DPODiffusionWrapper
    print(f"Loading model from {model_path} via {_model_loader.__name__}...")
    model, cfg = _model_loader(model_path)

    # Create DPO wrapper (we only use policy + compute_sft_loss)
    dpo = _wrapper_cls(model).to(device)
    print(f"Policy params: {sum(p.numel() for p in dpo.policy.parameters()):,}")

    # Load preference pairs (only use winners)
    train_path = Path(pairs_dir) / f"train_{mode}_{property_name}.pt"
    val_path = Path(pairs_dir) / f"val_{mode}_{property_name}.pt"

    print(f"Loading training pairs from {train_path}...")
    # SFT must train on the CLEAN split: it learns to denoise winner_crystal, so a
    # contaminated file would teach it to denoise bad structures .
    _train_meta = torch.load(train_path, weights_only=False).get("contamination")
    if _train_meta and _train_meta.get("flip_rate", 0.0) > 0:
        raise ValueError(
            f"{train_path} is a contaminated split (flip_rate="
            f"{_train_meta['flip_rate']}); SFT must use the clean split. Point "
            "--pairs_dir at the clean file (the baker writes <stem>.pt clean)."
        )
    train_dataset = PreferencePairDataset(str(train_path))
    val_dataset = PreferencePairDataset(str(val_path))

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_preference_pairs, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_preference_pairs, num_workers=0,
    )

    print(f"Train pairs: {len(train_dataset)}, Val pairs: {len(val_dataset)}")
    print(f"SFT training: using WINNER structures only")

    # Optimizer
    optimizer = torch.optim.AdamW(
        dpo.policy.parameters(), lr=lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01,
    )

    # Resume from checkpoint (policy weights + optimizer + scheduler)
    if resume_from is not None:
        print(f"Resuming SFT from checkpoint: {resume_from}")
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        dpo.policy.load_state_dict(ckpt["state_dict"], strict=False)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        # Advance scheduler to match already-completed epochs
        for _ in range(start_epoch):
            scheduler.step()
        print(f"  Resumed: starting from epoch {start_epoch}")

    # WandB
    run_name = wandb_run_name or f"{mode}_sft_{property_name}"
    wandb.init(
        project=wandb_project, name=run_name,
        config={
            "mode": mode, "stage": "sft",
            "lr": lr, "epochs": epochs, "batch_size": batch_size,
            "property": property_name, "seed": seed,
        },
    )

    # Win Rate eval setup
    if eval_property is None:
        eval_property = property_name
    baseline_pool = None
    win_rate_history = []
    eval_epoch_set = set()
    if eval_schedule:
        eval_epoch_set = {int(x.strip()) for x in eval_schedule.split(",")}
        print(f"Win Rate evaluation: custom schedule {sorted(eval_epoch_set)}, "
              f"then every {eval_every} epochs, ")
    if eval_every > 0 or eval_epoch_set:
        print(f"Win Rate evaluation: every {eval_every} epochs, "
              f"{eval_num_samples} samples, property={eval_property}")

    # Training loop
    best_val_loss = float("inf")
    print(f"\n{'='*60}")
    print(f"SFT Stage 1: epochs {start_epoch}–{epochs-1}, lr={lr}, batch_size={batch_size}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, epochs):
        dpo.policy.train()
        train_losses = []

        for winner_batch, _loser_batch in train_loader:
            winner_batch = winner_batch.to(device)

            sft_loss, sft_metrics = dpo.compute_sft_loss(winner_batch)

            optimizer.zero_grad()
            sft_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                dpo.policy.parameters(), gradient_clip
            )
            optimizer.step()

            train_losses.append(sft_loss.item())

        scheduler.step()
        avg_train_loss = np.mean(train_losses)

        # Validation
        dpo.policy.eval()
        val_losses = []
        val_metrics_accum = {}

        with torch.no_grad():
            for winner_batch, _loser_batch in val_loader:
                winner_batch = winner_batch.to(device)
                sft_loss, sft_metrics = dpo.compute_sft_loss(winner_batch)
                val_losses.append(sft_loss.item())
                for k, v in sft_metrics.items():
                    val_metrics_accum.setdefault(k, []).append(v)

        avg_val_loss = np.mean(val_losses)
        avg_val_metrics = {k: np.mean(v) for k, v in val_metrics_accum.items()}

        # Log to WandB
        log_dict = {
            "epoch": epoch,
            "train/sft_loss": avg_train_loss,
            "val/sft_loss": avg_val_loss,
            "train/grad_norm": grad_norm.item() if hasattr(grad_norm, 'item') else grad_norm,
            "train/lr": scheduler.get_last_lr()[0],
        }
        for k, v in avg_val_metrics.items():
            log_dict[f"val/{k}"] = v
        wandb.log(log_dict)

        print(f"Epoch {epoch:3d} | train_sft={avg_train_loss:.4f} | "
              f"val_sft={avg_val_loss:.4f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "state_dict": dpo.policy.state_dict(),
                "val_loss": avg_val_loss,
                "stage": "sft",
                "config": {
                    "lr": lr, "epochs": epochs,
                    "property": property_name,
                },
            }, save_path / "best_model.pt")
            print(f"  -> Saved best model (val_loss={avg_val_loss:.4f})")

        # Save periodic checkpoint
        if (epoch + 1) % save_every == 0:
            torch.save({
                "epoch": epoch,
                "state_dict": dpo.policy.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_loss": avg_val_loss,
                "stage": "sft",
            }, save_path / f"checkpoint_epoch{epoch:03d}.pt")

        # Win Rate evaluation
        should_eval = (eval_every > 0 and (epoch + 1) % eval_every == 0) or (epoch in eval_epoch_set)
        if should_eval:
            print(f"\n  --- Win Rate Evaluation (epoch {epoch}) ---")
            try:
                wr, wr_stats, baseline_pool = evaluate_win_rate(
                    policy_model=dpo.policy,
                    baseline_model_path=model_path,
                    mode=mode,
                    eval_property=eval_property,
                    num_samples=eval_num_samples,
                    seed=seed + epoch,
                    baseline_pool=baseline_pool,
                )
                wandb.log({
                    "eval/win_rate": wr,
                    "eval/valid_pairs": wr_stats.get("valid_pairs", 0),
                })
                win_rate_history.append({
                    "epoch": epoch, "win_rate": wr, **wr_stats,
                })
                print(f"    Win Rate ({eval_property}): {wr:.3f} "
                      f"({wr_stats.get('valid_pairs', 0)} pairs, "
                      f"gen={wr_stats.get('gen_time', 0):.0f}s)")
            except Exception as e:
                print(f"  Win Rate eval failed: {e}")

    # Final Win Rate evaluation
    if eval_every > 0 or eval_epoch_set:
        print(f"\n  --- Final Win Rate Evaluation ---")
        dpo.policy.eval()
        try:
            wr, wr_stats, baseline_pool = evaluate_win_rate(
                policy_model=dpo.policy,
                baseline_model_path=model_path,
                mode=mode,
                eval_property=eval_property,
                num_samples=eval_num_samples,
                seed=seed + epochs,
                baseline_pool=baseline_pool,
            )
            wandb.log({
                "eval/win_rate_final": wr,
                "eval/valid_pairs": wr_stats.get("valid_pairs", 0),
                "epoch": epochs - 1,
            })
            print(f"    Win Rate ({eval_property}): {wr:.3f} "
                  f"({wr_stats.get('valid_pairs', 0)} pairs, "
                  f"gen={wr_stats.get('gen_time', 0):.0f}s)")
            print(f"  Final Win Rate: {wr:.3f}")
        except Exception as e:
            print(f"  Final Win Rate eval failed: {e}")

    # Save final model
    torch.save({
        "epoch": epochs - 1,
        "state_dict": dpo.policy.state_dict(),
        "val_loss": avg_val_loss,
        "stage": "sft",
    }, save_path / "final_model.pt")

    # Save WR history
    if win_rate_history:
        import json
        with open(save_path / "win_rate_history.json", "w") as f:
            json.dump(win_rate_history, f, indent=2)

    wandb.finish()

    print(f"\nSFT training complete. Best val_loss={best_val_loss:.4f}")
    print(f"Model saved to {save_path}")
    print(f"Use this checkpoint as --sft_checkpoint in Stage 2 DPO training.")


def main(model_loader=None, wrapper_cls=None, argv=None):
    """CLI entry. Optional model_loader/wrapper_cls inject a non-default backend
    (e.g. the SCIGEN+ constrained model) while reusing arg parsing + the SFT loop.
    Both None ⇒ unconstrained behavior."""
    parser = argparse.ArgumentParser(description="SFT Stage 1 Training")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--pairs_dir", required=True)
    parser.add_argument("--mode", default="denovo",
                        choices=["denovo", "csp"])
    parser.add_argument("--property", default="energy")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--gradient_clip", type=float, default=1.0)
    parser.add_argument("--save_dir", default="checkpoints/sft_stage1")
    parser.add_argument("--wandb_project", default="diffcsp-dpo")
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_every", type=int, default=0)
    parser.add_argument("--eval_schedule", type=str, default=None,
                        help="Comma-separated eval epochs (e.g. '1,3,5,7')")
    parser.add_argument("--eval_num_samples", type=int, default=500)
    parser.add_argument("--eval_property", default=None)
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save checkpoint every N epochs (default 10). "
                             "Use --save_every 1 to capture ep0, ep4, etc.")
    parser.add_argument("--resume_from", default=None,
                        help="Path to SFT checkpoint to resume from")
    parser.add_argument("--start_epoch", type=int, default=0,
                        help="Epoch to start from when resuming (must match checkpoint)")
    args = parser.parse_args(argv)

    train_sft(
        model_loader=model_loader,
        wrapper_cls=wrapper_cls,
        model_path=args.model_path,
        pairs_dir=args.pairs_dir,
        mode=args.mode,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_clip=args.gradient_clip,
        save_dir=args.save_dir,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        property_name=args.property,
        seed=args.seed,
        eval_every=args.eval_every,
        eval_schedule=args.eval_schedule,
        eval_num_samples=args.eval_num_samples,
        eval_property=args.eval_property,
        save_every=args.save_every,
        resume_from=args.resume_from,
        start_epoch=args.start_epoch,
    )


if __name__ == "__main__":
    main()
