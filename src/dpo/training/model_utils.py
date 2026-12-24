"""Model loading utilities for DiffCSP checkpoints."""
import numpy as np
import torch
from pathlib import Path


def load_diffcsp_model(model_path):
    """Load a trained DiffCSP model."""
    from hydra import compose, initialize_config_dir
    import hydra as hydra_lib

    model_path = Path(model_path).resolve()

    with initialize_config_dir(str(model_path), version_base="1.1"):
        cfg = compose(config_name="hparams")

        model = hydra_lib.utils.instantiate(
            cfg.model,
            optim=cfg.optim,
            data=cfg.data,
            logging=cfg.logging,
            _recursive_=False,
        )

        ckpts = list(model_path.glob("*.ckpt"))
        ckpt_epochs = np.array(
            [int(c.stem.split("-")[0].split("=")[1]) for c in ckpts]
        )
        ckpt = str(ckpts[ckpt_epochs.argsort()[-1]])
        print(f"Loading checkpoint: {ckpt}")

        ckpt_data = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_data["state_dict"], strict=False)

        try:
            model.lattice_scaler = torch.load(
                model_path / "lattice_scaler.pt", weights_only=False
            )
            model.scaler = torch.load(
                model_path / "prop_scaler.pt", weights_only=False
            )
        except Exception:
            pass

    return model, cfg


def load_dpo_checkpoint(
    model_path,
    checkpoint_path,
    device="cpu",
    *,
    max_t=None,
    w_lattice=1.0,
    w_coord=1.0,
    w_type=1.0,
):
    """Rebuild a DPODiffusionWrapper and load a trained policy state dict.

    Mirrors the policy-init path inside ``train_dpo.main`` (build the base DiffCSP via
    :func:`load_diffcsp_model`, wrap in :class:`DPODiffusionWrapper`, load the checkpoint's
    ``state_dict`` into the policy; the reference stays as the base model). This lets the
    filtering pipeline load a trained filter/generator model **without** the training loop.

    Args:
        model_path: Hydra run dir for the base DiffCSP (config + scalers + base ckpt).
        checkpoint_path: Trained DPO/SFT checkpoint (``best_model.pt`` / ``last.ckpt``) whose
            ``state_dict`` is loaded into the policy. Bare state dicts are also accepted.
        device: Target device.
        max_t, w_lattice, w_coord, w_type: Wrapper construction args (match training).

    Returns:
        ``(dpo, cfg)`` — the wrapper (policy in eval mode) and the loaded Hydra config.
    """
    from dpo.models.dpo_wrapper import DPODiffusionWrapper

    model, cfg = load_diffcsp_model(model_path)
    dpo = DPODiffusionWrapper(
        model, max_t=max_t, w_lattice=w_lattice, w_coord=w_coord, w_type=w_type,
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    dpo.policy.load_state_dict(state, strict=False)
    dpo.policy.eval()
    print(f"Loaded DPO policy from {checkpoint_path} "
          f"(epoch {ckpt.get('epoch', '?') if isinstance(ckpt, dict) else '?'})")
    return dpo, cfg


def load_policy_checkpoints(dpo, policy_checkpoint, sft_checkpoint, resume_from, device):
    """Apply policy-only / two-stage / resume checkpoint loading to a DPO wrapper.

    - policy_checkpoint: load into policy only; reference stays as base.
    - sft_checkpoint (two-stage): load into both policy and reference (frozen).
    - resume_from: load policy state and advance the start epoch.

    Returns:
        start_epoch: int (0 unless resuming).
    """
    # C4 mode: load SFT checkpoint into policy only; reference stays as base model
    if policy_checkpoint is not None:
        print(f"Policy-init mode: loading policy from {policy_checkpoint} (reference stays as base)")
        pol_ckpt = torch.load(policy_checkpoint, map_location=device, weights_only=False)
        dpo.policy.load_state_dict(pol_ckpt["state_dict"], strict=False)
        print(f"  Policy initialized from SFT epoch {pol_ckpt.get('epoch', '?')}, "
              f"val_loss={pol_ckpt.get('val_loss', '?')}")
        print(f"  Reference model remains: base DiffCSP")

    # Two-stage mode: load SFT checkpoint as both policy and reference
    if sft_checkpoint is not None:
        print(f"Two-stage mode: loading SFT checkpoint from {sft_checkpoint}")
        sft_ckpt = torch.load(sft_checkpoint, map_location=device, weights_only=False)
        sft_state = sft_ckpt["state_dict"]
        dpo.policy.load_state_dict(sft_state, strict=False)
        dpo.reference.load_state_dict(sft_state, strict=False)
        dpo.reference.eval()
        for param in dpo.reference.parameters():
            param.requires_grad_(False)
        print(f"  Loaded SFT epoch {sft_ckpt.get('epoch', '?')}, "
              f"val_loss={sft_ckpt.get('val_loss', '?')}")
        print(f"  Policy and reference both initialized from SFT checkpoint")

    # Resume from DPO checkpoint (policy + optimizer, not reference)
    start_epoch = 0
    if resume_from is not None:
        print(f"Resuming from checkpoint: {resume_from}")
        resume_ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        if "state_dict" in resume_ckpt:
            dpo.policy.load_state_dict(resume_ckpt["state_dict"], strict=False)
        start_epoch = resume_ckpt.get("epoch", 0) + 1
        print(f"  Loaded policy from epoch {resume_ckpt.get('epoch', '?')}, "
              f"resuming at epoch {start_epoch}")

    return start_epoch
