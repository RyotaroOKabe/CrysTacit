"""DPO training loop for DiffCSP models.

Fine-tunes a pre-trained DiffCSP model using preference pairs with
either standard DPO or Hölder-DPO loss.

Includes:
- Shared noise between policy/reference (variance reduction)
- SFT regularization to prevent model collapse
- Chosen reward monitoring with early stopping on collapse
- Periodic Win Rate evaluation during training (--eval_every)

Usage:
    python -m dpo.training.train_dpo \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --pairs_dir data/preference_pairs/stage1_magmom/pairs \
        --mode denovo --loss_type holder_dpo \
        --beta 0.5 --gamma 2.0 --sft_weight 0.1 --epochs 50 --lr 1e-5 \
        --eval_every 10 --eval_num_samples 500 --eval_property energy
"""
import json
import torch

# A-column 9D cspnet hits CUBLAS_STATUS_INVALID_VALUE on cublasSgemmStridedBatched
# under torch 2.10.0+cu128 on Perlmutter A100s (legacy strided-batched GEMM kernel).
# Forcing the cuBLASLt backend avoids it. Proven for gen/score; applied here so
# A-column DPO *training* uses the same backend. No-op on the 6D scigen_dpo path.
if torch.cuda.is_available():
    torch.backends.cuda.preferred_blas_library("cublaslt")

import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

import wandb

from dpo.losses import standard_dpo_loss, holder_dpo_loss
from dpo.models.dpo_wrapper import DPODiffusionWrapper
from dpo.preference.dataset import PreferencePairDataset, collate_preference_pairs
from dpo.preference.pairing_strategies import inject_label_noise
from dpo.training.cli import build_parser
from dpo.training.data import setup_strata
from dpo.training.diagnostics import log_contamination_diagnostics
from dpo.training.io_utils import _robust_write, _probe_writable
from dpo.training.evaluation import _run_win_rate_eval
from dpo.training.model_utils import load_diffcsp_model, load_policy_checkpoints
from dpo.utils.relaxation_utils import relax_structures

# --- backward-compat re-export (external scripts import this from here) ---
# do not remove: scripts/analysis/*, scripts/eval/*, scripts/2026-05-22/23 do
# `from dpo.training.train_dpo import evaluate_win_rate`.
# (load_diffcsp_model is imported above for internal use and re-exported the same way.)
from dpo.training.evaluation import evaluate_win_rate  # noqa: F401


def _select_loss_fn(loss_type, beta, gamma):
    """Select and configure the DPO loss function.

    Note: "flip_aware_holder" returns the bare loss; train_dpo wraps it in a
    closure that injects the trainable eps parameter (Stage I of the
    flip-aware Hölder-Bayes procedure).

    Returns:
        (loss_fn, loss_kwargs) tuple.
    """
    if loss_type == "standard_dpo":
        return standard_dpo_loss, {"beta": beta, "label_smoothing": 0.0}
    elif loss_type in ("holder_dpo", "h_dpo"):
        return holder_dpo_loss, {"beta": beta, "gamma": gamma, "method": "h_dpo"}
    elif loss_type == "r_h_dpo":
        return holder_dpo_loss, {"beta": beta, "gamma": gamma, "method": "r_h_dpo"}
    elif loss_type == "flip_aware_holder":
        from dpo.losses.flip_aware_holder import flip_aware_holder_loss
        return flip_aware_holder_loss, {"beta": beta, "gamma": gamma}
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def _setup_optimizer(dpo, lr, epochs, extra_params=None, extra_lr=None):
    """Create optimizer and LR scheduler.

    Args:
        extra_params: Optional list of additional trainable tensors (e.g. the
            flip-rate parameter a of flip_aware_holder), added as a separate
            param group BEFORE the scheduler is built (CosineAnnealingLR reads
            base_lrs at init). None (default) = byte-identical behavior.
        extra_lr: Learning rate for extra_params (default: lr).

    Returns:
        (optimizer, scheduler) tuple.
    """
    trainable_params = [p for p in dpo.policy.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, weight_decay=1e-4,
    )
    if extra_params:
        optimizer.add_param_group(
            {"params": extra_params, "lr": extra_lr or lr, "weight_decay": 0.0}
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01,
    )
    return optimizer, scheduler


def _train_one_epoch(
    dpo, epoch_loader, optimizer, loss_fn, loss_kwargs,
    sft_weight, dw_weight_mode, gradient_clip,
    batch_adaptive_t, stratum_loaders, stratum_t_ranges, device,
    mc_t_samples=1,
):
    """Run one training epoch.

    Returns:
        (avg_loss, avg_metrics)
    """
    dpo.policy.train()
    train_losses = []
    train_metrics_list = []
    per_step_scale_list = []  # Phase 3.0: accumulate per-batch margin scale for median

    if batch_adaptive_t and stratum_loaders:
        total_T = dpo.policy.beta_scheduler.timesteps
        for s, s_loader in stratum_loaders.items():
            t_low, t_high = stratum_t_ranges[s]
            for winner_batch, loser_batch in s_loader:
                winner_batch = winner_batch.to(device)
                loser_batch = loser_batch.to(device)
                bs = winner_batch.num_graphs
                times = torch.randint(
                    max(1, t_low), min(t_high, total_T) + 1,
                    (bs,), device=device,
                )
                loss, metrics = dpo.compute_paired_loss(
                    winner_batch, loser_batch, loss_fn, loss_kwargs,
                    sft_weight=sft_weight, dw_weight_mode=dw_weight_mode,
                    override_times=times,
                )
                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    dpo.policy.parameters(), gradient_clip,
                )
                optimizer.step()
                train_losses.append(loss.item())
                metrics["grad_norm"] = grad_norm.item()
                train_metrics_list.append(metrics)
                if "per_step_margin_scale" in metrics:
                    per_step_scale_list.append(metrics["per_step_margin_scale"])
    else:
        for winner_batch, loser_batch in epoch_loader:
            winner_batch = winner_batch.to(device)
            loser_batch = loser_batch.to(device)

            loss, metrics = dpo.compute_paired_loss(
                winner_batch, loser_batch, loss_fn, loss_kwargs,
                sft_weight=sft_weight, dw_weight_mode=dw_weight_mode,
                mc_t_samples=mc_t_samples,
            )

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                dpo.policy.parameters(), gradient_clip,
            )

            optimizer.step()

            train_losses.append(loss.item())
            metrics["grad_norm"] = grad_norm.item()
            train_metrics_list.append(metrics)
            if "per_step_margin_scale" in metrics:
                per_step_scale_list.append(metrics["per_step_margin_scale"])

    avg_loss = np.mean(train_losses)
    avg_metrics = {
        k: np.mean([m[k] for m in train_metrics_list if k in m])
        for k in train_metrics_list[0]
    } if train_metrics_list else {}
    # Phase 3.0: add median of per-batch margin scale for WandB logging
    if per_step_scale_list:
        avg_metrics["per_step_margin_scale_median"] = float(np.median(per_step_scale_list))

    return avg_loss, avg_metrics


def _validate_one_epoch(dpo, val_loader, loss_fn, loss_kwargs, sft_weight, device):
    """Run one validation epoch.

    Returns:
        (avg_loss, avg_metrics)
    """
    dpo.policy.eval()
    val_losses = []
    val_metrics_list = []

    with torch.no_grad():
        for winner_batch, loser_batch in val_loader:
            winner_batch = winner_batch.to(device)
            loser_batch = loser_batch.to(device)

            loss, metrics = dpo.compute_paired_loss(
                winner_batch, loser_batch, loss_fn, loss_kwargs,
                sft_weight=sft_weight,
            )
            val_losses.append(loss.item())
            val_metrics_list.append(metrics)

    if val_losses:
        avg_loss = np.mean(val_losses)
        avg_metrics = {
            k: np.mean([m[k] for m in val_metrics_list if k in m])
            for k in val_metrics_list[0]
        }
    else:
        avg_loss = 0.0
        avg_metrics = {}

    return avg_loss, avg_metrics


def _save_checkpoint(dpo, optimizer, epoch, avg_val_loss, reward_acc,
                     chosen_reward, error_ratio, config_dict, save_path,
                     best_val_loss):
    """Save best model and periodic checkpoints.

    Only advances best_val_loss on successful write, so a transient I/O
    failure does not desync the in-memory bookkeeping from the on-disk file.

    Returns:
        Updated best_val_loss.
    """
    if avg_val_loss < best_val_loss:
        payload = {
            "epoch": epoch,
            "state_dict": dpo.policy.state_dict(),
            "val_loss": avg_val_loss,
            "reward_accuracy": reward_acc,
            "chosen_reward_mean": chosen_reward,
            "error_ratio_lattice": error_ratio,
            "config": config_dict,
        }
        ok = _robust_write(
            save_path / "best_model.pt",
            lambda tmp: torch.save(payload, tmp),
        )
        if ok:
            best_val_loss = avg_val_loss
            print(f"  -> Saved best model (val_loss={avg_val_loss:.4f})")

    if (epoch + 1) % 10 == 0:
        payload = {
            "epoch": epoch,
            "state_dict": dpo.policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss": avg_val_loss,
            "reward_accuracy": reward_acc,
            "chosen_reward_mean": chosen_reward,
        }
        _robust_write(
            save_path / f"checkpoint_epoch{epoch:03d}.pt",
            lambda tmp: torch.save(payload, tmp),
        )

    return best_val_loss


def train_dpo(
    model_path: str,
    pairs_dir: str,
    mode: str,
    loss_type: str = "holder_dpo",
    beta: float = 0.5,
    gamma: float = 2.0,
    lr: float = 1e-5,
    epochs: int = 50,
    batch_size: int = 32,
    gradient_clip: float = 1.0,
    sft_weight: float = 0.0,
    save_dir: str = "checkpoints/dpo_finetuned",
    wandb_project: str = "diffcsp-dpo",
    wandb_run_name: str | None = None,
    property_name: str = "magmom",
    seed: int = 42,
    eval_every: int = 0,
    eval_schedule: str | None = None,
    eval_num_samples: int = 500,
    eval_property: str | None = None,
    max_t: int | None = None,
    flip_rate: float = 0.0,
    adaptive_t: bool = False,
    curriculum: bool = False,
    curriculum_schedule: str = "50,100",
    dw_weight_mode: str = "off",
    batch_adaptive_t: bool = False,
    w_lattice: float = 1.0,
    w_coord: float = 1.0,
    w_type: float = 1.0,
    sft_checkpoint: str | None = None,
    policy_checkpoint: str | None = None,
    resume_from: str | None = None,
    apply_T: bool = True,
    relax_eval: bool = False,
    n_pairs: int | None = None,
    dpo_pairs_file: str | None = None,
    mc_t_samples: int = 1,
    model_loader=None,
    wrapper_cls=None,
    win_rate_fn=None,
    flip_eps_init: float = 0.05,
    eps_lr: float = None,
    eps_prior_a: float = 1.0,
    eps_prior_b: float = 4.0,
    freeze_eps: bool = False,
):
    """Main DPO training loop.

    Args:
        eval_every: Compute Win Rate every N epochs (0=disabled).
        eval_num_samples: Number of structures to generate for Win Rate.
        eval_property: Property for Win Rate eval (defaults to property_name).
        max_t: Maximum timestep for DPO noise sampling (None=full schedule).
        flip_rate: Fraction of training pairs to flip (swap winner/loser).
            Used for Phase 2A noise robustness validation.
        adaptive_t: If True, sample T based on pair margin (per-sample).
        curriculum: If True, gradually introduce harder pairs over training.
        curriculum_schedule: Comma-separated epoch boundaries (e.g., "50,100").
        dw_weight_mode: Weight each pair by its PROPERTY margin |dW|:
            "off" | "inverse" (1/|dW|, historical) | "linear" | "quadratic".
        batch_adaptive_t: If True, group pairs by stratum into separate
            loaders with stratum-specific T ranges.
        apply_T: If True (default), multiply margin by T (diffusion horizon) before
            β·margin in both the DPO loss and the ε̂ diagnostic. Reproduces
            the paper's σ-arg scale β·T·g_θ(t) (material_dpo.tex line 316-321).
            Set False to revert to the historical v1.2-diag-log scale β·margin.
            Default aligns with the CLI (--apply_T default=True) and the loss-fn defaults.
        mc_t_samples: Timestep draws averaged per optimizer step . 1 (default) = current behavior
            (byte-identical). >1 reduces gradient variance; incompatible with
            batch_adaptive_t (which uses override_times) and per_step_norm.
            Validation always runs at mc_t_samples=1.
        model_loader: Optional callable ``model_path -> (model, cfg)`` used to
            load the policy model. Defaults to ``load_diffcsp_model`` (the
            unconstrained DiffCSP loader) when None — byte-identical to historical
            behavior. The SCIGEN+ constrained entry injects
            ``scigen_dpo.models.load_constrained_model``.
        wrapper_cls: Optional ``DPODiffusionWrapper`` subclass used to wrap the
            policy. Defaults to ``DPODiffusionWrapper`` when None. The constrained
            entry injects ``ConstrainedDPODiffusionWrapper`` (6D lattice channel).
        win_rate_fn: Optional callable with the same signature as
            ``_run_win_rate_eval`` used for the periodic/final Win Rate eval.
            Defaults to ``_run_win_rate_eval`` (unconstrained generation) when None.
            The constrained entry injects
            ``scigen_dpo.evaluation.constrained_win_rate.run_constrained_win_rate_eval``.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Validate --dpo_pairs_file argument combinations up front (before the expensive
    # model load), so bad invocations fail fast.
    if dpo_pairs_file is not None:
        if flip_rate > 0:
            raise ValueError(
                "--dpo_pairs_file already contains baked flips; pass --flip_rate 0.0 "
                f"(got flip_rate={flip_rate})."
            )
        if n_pairs is not None:
            raise ValueError(
                "--n_pairs cannot be combined with a baked --dpo_pairs_file: subsampling "
                "reindexes pairs and breaks the baked flipped_indices alignment. Bake from "
                "a smaller clean set instead."
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_path = Path(save_dir) / f"{mode}_{loss_type}_{property_name}"
    save_path.mkdir(parents=True, exist_ok=True)
    _probe_writable(save_path)

    # Load model (default loader = unconstrained DiffCSP; constrained entry injects
    # load_constrained_model). Default None preserves historical behavior exactly.
    _model_loader = model_loader or load_diffcsp_model
    _wrapper_cls = wrapper_cls or DPODiffusionWrapper
    _wr_fn = win_rate_fn or _run_win_rate_eval
    print(f"Loading model from {model_path} via {_model_loader.__name__}...")
    model, cfg = _model_loader(model_path)

    # Create DPO wrapper (policy + frozen reference)
    dpo = _wrapper_cls(model, max_t=max_t, adaptive_t=adaptive_t,
                       w_lattice=w_lattice, w_coord=w_coord,
                       w_type=w_type).to(device)

    start_epoch = load_policy_checkpoints(
        dpo, policy_checkpoint, sft_checkpoint, resume_from, device,
    )

    total_T = dpo.policy.beta_scheduler.timesteps
    effective_max_t = max_t if max_t is not None else total_T
    print(f"Policy params: {sum(p.numel() for p in dpo.policy.parameters() if p.requires_grad):,} trainable"
          f" / {sum(p.numel() for p in dpo.policy.parameters()):,} total")
    print(f"Reference params (frozen): {sum(p.numel() for p in dpo.reference.parameters()):,}")
    print(f"Timestep range: [1, {effective_max_t}] (total schedule: {total_T})")
    print(f"Diffusion horizon T = {total_T}")
    print(f"apply_T={apply_T}" + (f", effective σ-arg scale = β·T = {beta}·{total_T} = {beta * total_T:.4g}"
                                    if apply_T else " (σ-arg = β·margin, v1.2 default)"))
    if adaptive_t:
        print(f"Adaptive T enabled: margin→T bins = {dpo.adaptive_t_bins}")

    # Load preference pairs. By default the train split is derived from pairs_dir;
    # --dpo_pairs_file overrides it with a pre-baked Case (i) contaminated file whose
    # flips (and flipped_indices) are baked in at construction time.
    if dpo_pairs_file is not None:
        train_path = Path(dpo_pairs_file)  # arg combinations validated at function entry
    else:
        train_path = Path(pairs_dir) / f"train_{mode}_{property_name}.pt"
    val_path = Path(pairs_dir) / f"val_{mode}_{property_name}.pt"

    print(f"Loading training pairs from {train_path}...")
    train_dataset = PreferencePairDataset(str(train_path))
    val_dataset = PreferencePairDataset(str(val_path))

    # Recover the baked contamination set (Case (i)) so per-epoch ε̂ diagnostics and any
    # downstream mislabel analysis see the same ground-truth flipped indices.
    baked_contamination = None
    if dpo_pairs_file is not None:
        baked = torch.load(train_path, weights_only=False).get("contamination")
        if baked and baked.get("flip_rate", 0.0) > 0:
            baked_contamination = baked
            print(f"Loaded baked contamination: flip_rate={baked['flip_rate']}, "
                  f"{baked['n_flipped']}/{baked['n_total']} flipped (seed={baked['seed']})")

    # Data size scaling: subsample training set if --n_pairs specified
    # (forbidden together with a baked --dpo_pairs_file; validated at function entry).
    if n_pairs is not None and n_pairs < len(train_dataset.pairs):
        original_n = len(train_dataset.pairs)
        rng = torch.Generator().manual_seed(seed)
        idx = torch.randperm(original_n, generator=rng)[:n_pairs].tolist()
        train_dataset.pairs = [train_dataset.pairs[i] for i in idx]
        train_dataset.num_pairs = len(train_dataset.pairs)
        print(f"Subsampled train set: {n_pairs}/{original_n} pairs (seed={seed})")

    # Label noise. Case (iii) ephemeral: --flip_rate flips a fixed subset once, in memory,
    # via the shared inject_label_noise helper (byte-identical to the historical inline
    # block). Case (i) baked: the flips are already in the file loaded via --dpo_pairs_file,
    # so flip_rate is 0 here and flipped_indices comes from the baked metadata.
    flipped_indices = []
    if flip_rate > 0:
        train_dataset.pairs, flipped_indices = inject_label_noise(
            train_dataset.pairs, flip_rate, seed
        )
        train_dataset.num_pairs = len(train_dataset.pairs)
        print(f"Flipped {len(flipped_indices)}/{len(train_dataset)} training pairs "
              f"({flip_rate*100:.0f}% noise)")
    elif baked_contamination is not None:
        flipped_indices = baked_contamination["flipped_indices"]

    # The true contamination fraction in the train set: the CLI --flip_rate for the
    # ephemeral path, or the baked rate when loading via --dpo_pairs_file. Used to label
    # the ε̂ diagnostics and the flip_metadata.
    effective_flip_rate = (
        baked_contamination["flip_rate"] if baked_contamination is not None else flip_rate
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_preference_pairs, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_preference_pairs, num_workers=0,
    )

    print(f"Train pairs: {len(train_dataset)}, Val pairs: {len(val_dataset)}")

    # Curriculum / batch-adaptive-T stratum setup
    strata = setup_strata(train_dataset, curriculum, curriculum_schedule,
                          batch_adaptive_t, dw_weight_mode, batch_size)
    stratum_indices = strata["stratum_indices"]
    n_strata = strata["n_strata"]
    boundaries = strata["boundaries"]
    stage1_strata = strata["stage1_strata"]
    stage2_strata = strata["stage2_strata"]
    stratum_loaders = strata["stratum_loaders"]
    stratum_t_ranges = strata["stratum_t_ranges"]

    # Select loss function
    loss_fn, loss_kwargs = _select_loss_fn(loss_type, beta, gamma)
    # Phase 1.3: inject apply_T + T into loss_kwargs so every call-site picks them up
    if apply_T:
        loss_kwargs["apply_T"] = True
        loss_kwargs["T"] = total_T
    print(f"Loss: {loss_type}, beta={beta}, gamma={gamma}, sft_weight={sft_weight}"
          + (f", w_lattice={w_lattice}" if w_lattice != 1.0 else ""))

    # flip_aware_holder (Stage I): trainable eps(a) = sigmoid(a)/2 injected via a
    # closure around the loss. Per-step prior weight is 1/n_train: the data term
    # is a batch MEAN, so an epoch of steps sums to (1/B)*[sum_i l_i] +
    # (n/B)*w*(-log pi); matching eq:train-objective's sum_i l_i + (-log pi)
    # requires w = 1/n. (Until 2026-07-25 this was B/n — a x-batch-size
    # overweight of the prior; frozen-eps runs are unaffected, trainable-eps
    # runs shift eps only negligibly, see the L2 verification note deviation #4.)
    # Other loss types take the `is None` branches — byte-identical behavior.
    flip_a_raw = None
    if loss_type == "flip_aware_holder":
        import math as _math
        from dpo.losses.flip_aware_holder import eps_from_raw, log_prior_eps_beta
        eps0 = min(max(flip_eps_init, 1e-4), 0.499)
        a0 = _math.log(2.0 * eps0 / (1.0 - 2.0 * eps0))
        flip_a_raw = torch.tensor(
            a0, dtype=torch.float32, device=device,
            requires_grad=not freeze_eps,
        )
        _prior_w = 1.0 / max(len(train_dataset), 1)
        _base_loss_fn = loss_fn

        def loss_fn(**kw):  # noqa: F811 — deliberate wrap of the selected loss
            eps = eps_from_raw(flip_a_raw)
            loss, met = _base_loss_fn(eps=eps, **kw)
            if flip_a_raw.requires_grad:
                prior_term = -_prior_w * log_prior_eps_beta(
                    eps, eps_prior_a, eps_prior_b
                )
                if loss.dim() == 0:
                    loss = loss + prior_term
                else:
                    # Per-sample path (|dW| weighting). The caller finishes with
                    # a weighted .mean() whose weights average to 1, so adding
                    # prior_term to EVERY element contributes exactly
                    # prior_term -- matching the scalar branch above. Dividing
                    # by numel() here under-weighted the prior by the batch
                    # size; latent until 2026-08-09 because no run had ever
                    # combined weighting with a trainable eps.
                    loss = loss + prior_term
            return loss, met

        print(f"flip_aware_holder: eps_init={eps0}, "
              f"{'FROZEN' if freeze_eps else 'trainable'}, "
              f"prior 2eps~Beta({eps_prior_a},{eps_prior_b}), "
              f"eps_lr={eps_lr or lr}")

    # Optimizer (flip_a_raw joins as an extra param group when trainable)
    _extra = [flip_a_raw] if (flip_a_raw is not None and not freeze_eps) else None
    optimizer, scheduler = _setup_optimizer(
        dpo, lr, epochs, extra_params=_extra, extra_lr=eps_lr,
    )

    # WandB logging
    run_name = wandb_run_name or f"{mode}_{loss_type}_{property_name}"
    wandb.init(
        project=wandb_project, name=run_name,
        config={
            "mode": mode, "loss_type": loss_type,
            "beta": beta, "gamma": gamma,
            "lr": lr, "epochs": epochs, "batch_size": batch_size,
            "sft_weight": sft_weight,
            "property": property_name, "seed": seed,
            "shared_noise": True,
            "w_lattice": w_lattice, "w_coord": w_coord, "w_type": w_type,
            "max_t": max_t, "effective_max_t": effective_max_t,
            "flip_rate": flip_rate, "n_flipped": len(flipped_indices),
            "apply_T": apply_T,
        },
    )

    # Win Rate evaluation setup
    if eval_property is None:
        eval_property = property_name
    baseline_pool = None  # Lazy-generated on first eval
    win_rate_history = []

    # Contamination ratio tracking (Hölder DPO only)
    is_holder = loss_type in ("holder_dpo", "h_dpo", "r_h_dpo")
    epsilon_hat_history = [] if is_holder else None
    eps_hat_path = save_path / "epsilon_hat_history.json"
    sigma_arg_history: list[dict] = []  # Phase 1.2: σ-arg + Hölder gradient-weight history

    # Save flipped indices for post-training mislabel precision analysis (effective_flip_rate
    # reports the dataset's true rate — baked rate for Case (i), --flip_rate otherwise).
    if flipped_indices:
        flip_meta = {
            "flip_rate": effective_flip_rate,
            "n_flipped": len(flipped_indices),
            "n_train": len(train_dataset),
            "flipped_indices": flipped_indices,
            "source": "baked" if baked_contamination is not None else "ephemeral",
        }
        with open(save_path / "flip_metadata.json", "w") as f:
            json.dump(flip_meta, f, indent=2)
        print(f"Saved flip metadata ({len(flipped_indices)} indices) → "
              f"{save_path / 'flip_metadata.json'}")

    # Parse eval schedule
    eval_epoch_set = set()
    if eval_schedule:
        eval_epoch_set = {int(x.strip()) for x in eval_schedule.split(",")}
        print(f"Win Rate evaluation: custom schedule {sorted(eval_epoch_set)}, "
              f"then every {eval_every} epochs, ")
    if eval_every > 0 or eval_epoch_set:
        print(f"Win Rate evaluation: every {eval_every} epochs, "
              f"{eval_num_samples} samples, property={eval_property}")

    # Collapse detection thresholds
    # Scale by beta (chosen_reward is beta-scaled) and by timestep range
    # (lower max_t → stronger signal → larger reward magnitudes)
    t_scale = 1000.0 / effective_max_t  # max_t=200 → 5×, max_t=1000 → 1×
    COLLAPSE_CHOSEN_REWARD_THRESHOLD = -5.0 * max(beta, 1.0) * t_scale
    COLLAPSE_PATIENCE = 5
    collapse_count = 0

    # Training loop
    best_val_loss = float("inf")
    config_dict = {
        "loss_type": loss_type, "beta": beta,
        "gamma": gamma, "sft_weight": sft_weight,
    }
    sft_weight_history: list[dict] = []

    for epoch in range(start_epoch, epochs):
        sft_weight_t = sft_weight
        sft_weight_history.append({"epoch": epoch, "sft_weight": sft_weight_t})

        # Curriculum: select active pairs for this epoch (dynamic n_strata)
        if curriculum:
            if epoch < boundaries[0]:
                active_indices = sum((stratum_indices[s] for s in stage1_strata), [])
            elif epoch < boundaries[1]:
                active_indices = sum((stratum_indices[s] for s in stage2_strata), [])
            else:
                active_indices = list(range(len(train_dataset)))
            subset = torch.utils.data.Subset(train_dataset, active_indices)
            epoch_loader = DataLoader(
                subset, batch_size=batch_size, shuffle=True,
                collate_fn=collate_preference_pairs, num_workers=0,
            )
        else:
            epoch_loader = train_loader

        # Train
        avg_train_loss, avg_train_metrics = _train_one_epoch(
            dpo, epoch_loader, optimizer, loss_fn, loss_kwargs,
            sft_weight_t, dw_weight_mode, gradient_clip,
            batch_adaptive_t, stratum_loaders, stratum_t_ranges, device,
            mc_t_samples=mc_t_samples,
        )
        scheduler.step()

        # Validate
        avg_val_loss, avg_val_metrics = _validate_one_epoch(
            dpo, val_loader, loss_fn, loss_kwargs, sft_weight_t, device,
        )
        if not avg_val_metrics:
            avg_val_loss = avg_train_loss
            avg_val_metrics = avg_train_metrics

        # Compute error ratio (policy vs reference) for collapse detection
        policy_err = avg_val_metrics.get("winner_policy_error_lattice", 0)
        ref_err = max(avg_val_metrics.get("winner_ref_error_lattice", 1), 1e-8)
        error_ratio = policy_err / ref_err

        # Log
        log_dict = {
            "epoch": epoch,
            "train/loss": avg_train_loss,
            "val/loss": avg_val_loss,
            "lr": scheduler.get_last_lr()[0],
            "val/error_ratio_lattice": error_ratio,
            "sft_weight_t": sft_weight_t,
        }
        for k, v in avg_train_metrics.items():
            log_dict[f"train/{k}"] = v
        for k, v in avg_val_metrics.items():
            log_dict[f"val/{k}"] = v
        wandb.log(log_dict)

        chosen_reward = avg_val_metrics.get("chosen_reward_mean", 0)
        reward_acc = avg_val_metrics.get("reward_accuracy", 0)
        sft_loss_val = avg_val_metrics.get("sft_loss", 0)

        print(f"Epoch {epoch:3d} | train_loss={avg_train_loss:.4f} | "
              f"val_loss={avg_val_loss:.4f} | "
              f"reward_acc={reward_acc:.3f} | "
              f"chosen_r={chosen_reward:.3f} | "
              f"err_ratio={error_ratio:.1f}"
              + (f" | sft={sft_loss_val:.4f}[w={sft_weight_t:.3f}]" if sft_weight_t > 0 else "")
              + (f" | eps={avg_train_metrics['eps']:.4f}"
                 if "eps" in avg_train_metrics else ""))

        # Collapse detection
        if chosen_reward < COLLAPSE_CHOSEN_REWARD_THRESHOLD:
            collapse_count += 1
            print(f"  WARNING: chosen_reward={chosen_reward:.3f} < "
                  f"{COLLAPSE_CHOSEN_REWARD_THRESHOLD} "
                  f"({collapse_count}/{COLLAPSE_PATIENCE})")
            if collapse_count >= COLLAPSE_PATIENCE:
                print(f"  EARLY STOP: Model collapse detected "
                      f"(chosen_reward < {COLLAPSE_CHOSEN_REWARD_THRESHOLD} "
                      f"for {COLLAPSE_PATIENCE} epochs)")
                break
        else:
            collapse_count = 0

        # Save checkpoints
        best_val_loss = _save_checkpoint(
            dpo, optimizer, epoch, avg_val_loss, reward_acc,
            chosen_reward, error_ratio, config_dict, save_path, best_val_loss,
        )

        # Contamination ratio estimation every epoch (Hölder DPO only, Eq. 11)
        if is_holder and epsilon_hat_history is not None:
            log_contamination_diagnostics(
                dpo, train_loader, beta, device, apply_T, total_T, gamma, epoch,
                epsilon_hat_history, sigma_arg_history, save_path, eps_hat_path,
                effective_flip_rate,
            )

        # Periodic Win Rate evaluation
        should_eval = (eval_every > 0 and (epoch + 1) % eval_every == 0) or (epoch in eval_epoch_set)
        if should_eval:
            baseline_pool = _wr_fn(
                dpo, model_path, mode, eval_property, eval_num_samples,
                seed, baseline_pool, device, win_rate_history, save_path, epoch,
                relax_eval=relax_eval,
            )

    # Final Win Rate evaluation
    if eval_every > 0 or eval_epoch_set:
        print(f"\n  --- Final Win Rate Evaluation ---")
        dpo.policy.eval()
        baseline_pool = _wr_fn(
            dpo, model_path, mode, eval_property, eval_num_samples,
            seed, baseline_pool, device, win_rate_history, save_path,
            epochs - 1,
            relax_eval=relax_eval,
        )
        # Log final WR separately for easy WandB filtering
        if win_rate_history and win_rate_history[-1].get("epoch") == epochs - 1:
            wr = win_rate_history[-1]["win_rate"]
            wandb.log({"eval/win_rate_final": wr, "epoch": epochs - 1})
            print(f"  Final Win Rate: {wr:.3f}")

    # Write sft_weight schedule history for post-hoc inspection
    def _dump_sft_history(tmp):
        with open(tmp, "w") as f:
            json.dump(sft_weight_history, f, indent=2)

    _robust_write(save_path / "sft_weight_history.json", _dump_sft_history)
    print(f"  sft_weight_history written to {save_path / 'sft_weight_history.json'}")

    wandb.finish()
    print(f"\nDPO training complete. Best val_loss={best_val_loss:.4f}")
    print(f"Model saved to {save_path}")


def main(model_loader=None, wrapper_cls=None, win_rate_fn=None, argv=None):
    """CLI entry. Optional model_loader/wrapper_cls/win_rate_fn inject a non-default
    model backend + eval (e.g. the SCIGEN+ constrained model) while reusing the full
    arg parsing and training machinery. All None ⇒ unconstrained DiffCSP-DPO."""
    args = build_parser().parse_args(argv)

    train_dpo(
        model_loader=model_loader,
        wrapper_cls=wrapper_cls,
        win_rate_fn=win_rate_fn,
        model_path=args.model_path,
        pairs_dir=args.pairs_dir,
        mode=args.mode,
        loss_type=args.loss_type,
        beta=args.beta,
        gamma=args.gamma,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_clip=args.gradient_clip,
        sft_weight=args.sft_weight,
        save_dir=args.save_dir,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        property_name=args.property,
        seed=args.seed,
        eval_every=args.eval_every,
        eval_schedule=args.eval_schedule,
        eval_num_samples=args.eval_num_samples,
        eval_property=args.eval_property,
        max_t=args.max_t,
        flip_rate=args.flip_rate,
        adaptive_t=args.adaptive_t,
        curriculum=args.curriculum,
        curriculum_schedule=args.curriculum_schedule,
        # --margin_weight is the deprecated alias; --dw_weight_mode wins.
        dw_weight_mode=(args.dw_weight_mode if args.dw_weight_mode != "off"
                        else ("inverse" if args.margin_weight else "off")),
        batch_adaptive_t=args.batch_adaptive_t,
        w_lattice=args.w_lattice,
        w_coord=args.w_coord,
        w_type=args.w_type,
        sft_checkpoint=args.sft_checkpoint,
        policy_checkpoint=args.policy_checkpoint,
        resume_from=args.resume_from,
        apply_T=args.apply_T,
        n_pairs=args.n_pairs,
        relax_eval=args.relax_eval,
        dpo_pairs_file=args.dpo_pairs_file,
        mc_t_samples=args.mc_t_samples,
        flip_eps_init=args.flip_eps_init,
        eps_lr=args.eps_lr,
        eps_prior_a=args.eps_prior_a,
        eps_prior_b=args.eps_prior_b,
        freeze_eps=args.freeze_eps,
    )


if __name__ == "__main__":
    main()
