"""DPO wrapper for DiffCSP diffusion models.

Wraps a trained DiffCSP model to compute improvement scores for DPO training.
The improvement score is a tractable proxy for the diffusion log-likelihood:

    I_θ(x; ω) = Σ_z w^(z) * [d_ref^(z) - d_θ^(z)]

where z ∈ {lattice, coords, types}, d is the denoising error, and w^(z) are
CONSTANT per-channel weights (w_lattice/w_coord/w_type, default 1.0). The
default reproduces the plain channel sum used in the paper. The
schedule-implied per-timestep weights ω_t^(z) of the method notes are the
documented alternative and are NOT applied here — see the NOTE on
DPODiffusionWrapper below.

Note on ω: throughout the paper ω denotes the random draw (t, ζ_L, ζ_F, ζ_A),
NOT a weight. Weights are written w.

Key design: policy and reference SHARE the same noise samples to reduce
gradient variance (paired comparison).
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean

from diffcsp.common.data_utils import lattice_params_to_matrix_torch


DW_WEIGHT_CLAMP = 0.05


def dw_pair_weights(pair_dw, mode: str, device=None):
    """Per-pair loss weights from the PROPERTY margin |dW|, normalised to mean 1.

    ⚠️ NAMING: two different things are called "margin" in this codebase.
      * pair_dw (batch.margin) = the PROPERTY margin |dW| = |W(win) - W(lose)|,
        an attribute of the DATA. That is what this weights by.
      * "margin" inside a loss = the REWARD margin, winner_scores -
        loser_scores, an output of the MODEL. Never weighted by here.
    The serialized field keeps its historical name -- renaming it would
    invalidate every .pt on disk -- so it is moved into `pair_dw` at the point
    of use. |dW| is non-negative by construction (0 negatives in 16,860 pairs,
    min 0.010), so no abs() is applied.

    Args:
        pair_dw: tensor of |dW|, one entry per pair.
        mode: "inverse" (1/|dW|, the pre-2026-08 behaviour, which UP-weights
            near-ties), "linear" (|dW|), or "quadratic" (|dW|^2).
        device: optional device to move the weights to.

    Returns:
        Tensor of shape (n_pairs,) whose mean is 1.

    Mean 1 keeps the effective learning rate identical across modes. The clamp
    keeps every pair's gradient alive -- a zero weight would silently turn
    weighting into subsetting, which Stage A/B showed loses to using all the
    data. reshape(-1) rather than squeeze(): with one pair in the batch,
    squeeze() collapses (1,) to a 0-dim scalar.
    """
    dw = pair_dw.reshape(-1)
    if device is not None:
        dw = dw.to(device)
    dw = dw.clamp(min=DW_WEIGHT_CLAMP)
    if mode == "inverse":
        w = 1.0 / dw
    elif mode == "linear":
        w = dw
    elif mode == "quadratic":
        w = dw ** 2
    else:
        raise ValueError(f"unknown dw_weight_mode: {mode!r}")
    return w / w.mean()


class DPODiffusionWrapper(nn.Module):
    """Wraps a DiffCSP diffusion model for DPO training.

    Manages both the policy model (trainable) and reference model (frozen).
    Computes improvement scores as the DPO log-likelihood proxy.
    """

    # NOTE (Phase 1.6, paper-code alignment): w_lattice/w_coord/w_type are scalar
    # channel multipliers that are NOT specified in the paper (material_dpo.tex
    # uses only the per-channel per-timestep weights ω_t^(z) embedded inside each
    # I_θ^(z), summed plainly across channels — see line 294, eq:I_total). Setting
    # w_* != 1.0 deviates from the paper's prescription. Defaults of 1.0 reproduce
    # the paper's plain channel-sum form. Non-default values should be documented
    # in any progress report that uses them.
    def __init__(self, policy_model, freeze_reference=True, max_t=None,
                 adaptive_t=False, adaptive_t_bins=None,
                 w_lattice=1.0, w_coord=1.0, w_type=1.0):
        """Initialize DPO wrapper.

        Args:
            policy_model: Trained DiffCSP diffusion model (CSPDiffusion).
            freeze_reference: If True, deep-copy and freeze the reference model.
            max_t: Maximum timestep for DPO noise sampling. If None, uses the
                full diffusion schedule (model.beta_scheduler.timesteps).
                Controls how much noise is added before computing the DPO loss.
                Lower = less noise (subtle differences visible, weak signal).
                Higher = more noise (information destroyed, no signal).
            adaptive_t: If True, sample T based on pair margin. Small-margin
                (structural) pairs get low T; large-margin (compositional)
                pairs get high T. Requires margin metadata in batch.
            adaptive_t_bins: List of (margin_low, margin_high, t_low, t_high)
                tuples. Default: [(0, 0.3, 1, 200), (0.3, 1.0, 100, 600),
                (1.0, inf, 400, 1000)].
            w_lattice: Weight for lattice channel in improvement score.
                Default 1.0 (equal weighting). Lower values reduce lattice
                contribution to DPO gradient, preventing lattice explosion.
            w_coord: Weight for coordinate channel. Default 1.0.
            w_type: Weight for atom type channel. Default 1.0.
        """
        super().__init__()
        self.policy = policy_model
        self.max_t = max_t
        self.adaptive_t = adaptive_t
        self.w_lattice = w_lattice
        self.w_coord = w_coord
        self.w_type = w_type
        self.adaptive_t_bins = adaptive_t_bins or [
            (0.0, 0.3, 1, 200),     # small margin → low T (structural)
            (0.3, 1.0, 100, 600),   # medium margin → mid T
            (1.0, float("inf"), 400, 1000),  # large margin → high T (compositional)
        ]

        # Create frozen reference model (deep copy of initial policy)
        self.reference = copy.deepcopy(policy_model)
        if freeze_reference:
            self.reference.eval()
            for param in self.reference.parameters():
                param.requires_grad_(False)

    def _sample_timesteps(self, batch_size, device, margins=None):
        """Sample timesteps for DPO, respecting max_t if set.

        If adaptive_t is enabled and margins are provided, each sample's
        timestep range is determined by its margin bin.
        """
        total_T = self.policy.beta_scheduler.timesteps

        if self.adaptive_t and margins is not None:
            # Per-sample T range based on margin
            times = torch.zeros(batch_size, dtype=torch.long, device=device)
            for i in range(batch_size):
                m = margins[i].item()
                t_low, t_high = 1, total_T
                for margin_lo, margin_hi, tl, th in self.adaptive_t_bins:
                    if margin_lo <= m < margin_hi:
                        t_low = max(1, tl)
                        t_high = min(th, total_T)
                        break
                times[i] = torch.randint(t_low, t_high + 1, (1,))
            return times

        upper = self.max_t if self.max_t is not None else total_T
        upper = min(upper, total_T)
        return torch.randint(1, upper + 1, (batch_size,), device=device)

    def _prepare_noisy_inputs(self, model, batch, times):
        """Pre-sample all noise and build noisy inputs for a batch.

        Returns a dict of pre-computed values that can be passed to
        _forward_with_noise for both policy and reference models.
        """
        device = next(model.parameters()).device

        time_emb = model.time_embedding(times)

        alphas_cumprod = model.beta_scheduler.alphas_cumprod[times]
        c0 = torch.sqrt(alphas_cumprod)
        c1 = torch.sqrt(1.0 - alphas_cumprod)

        sigmas = model.sigma_scheduler.sigmas[times]
        sigmas_norm = model.sigma_scheduler.sigmas_norm[times]

        lattices = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords

        is_denovo = (hasattr(model, 'hparams')
                     and hasattr(model.hparams, 'cost_type')
                     and model.hparams.cost_type > 1e-5)

        # Sample noise ONCE — shared between policy and reference
        rand_l = torch.randn_like(lattices)
        rand_x = torch.randn_like(frac_coords)

        # Build noisy inputs
        input_lattice = c0[:, None, None] * lattices + c1[:, None, None] * rand_l
        sigmas_per_atom = sigmas.repeat_interleave(batch.num_atoms)[:, None]
        sigmas_norm_per_atom = sigmas_norm.repeat_interleave(batch.num_atoms)[:, None]
        input_frac_coords = (frac_coords + sigmas_per_atom * rand_x) % 1.0

        if model.keep_coords:
            input_frac_coords = frac_coords
        if model.keep_lattice:
            input_lattice = lattices

        rand_t = None
        atom_type_input = None
        if is_denovo:
            # Single source of truth: the same constant the DiffCSP de-novo model
            # one-hots with (diffusion_w_type.py). Do NOT re-declare it here — the
            # paper states A ∈ R^{N×100} on the strength of this value.
            # Imported lazily to match the d_log_p_wrapped_normal import below.
            from diffcsp.pl_modules.diffusion_w_type import MAX_ATOMIC_NUM
            gt_onehot = F.one_hot(
                batch.atom_types - 1, num_classes=MAX_ATOMIC_NUM
            ).float()
            rand_t = torch.randn_like(gt_onehot)
            atom_type_input = (
                c0.repeat_interleave(batch.num_atoms)[:, None] * gt_onehot
                + c1.repeat_interleave(batch.num_atoms)[:, None] * rand_t
            )
        else:
            atom_type_input = batch.atom_types

        return {
            "time_emb": time_emb,
            "input_lattice": input_lattice,
            "input_frac_coords": input_frac_coords,
            "atom_type_input": atom_type_input,
            "rand_l": rand_l,
            "rand_x": rand_x,
            "rand_t": rand_t,
            "sigmas_per_atom": sigmas_per_atom,
            "sigmas_norm_per_atom": sigmas_norm_per_atom,
            "is_denovo": is_denovo,
        }

    def _forward_with_noise(self, model, batch, noise_inputs):
        """Run decoder forward pass using pre-computed noisy inputs.

        This allows policy and reference to use identical noise samples.
        """
        batch_size = batch.num_graphs
        device = next(model.parameters()).device

        decoder_out = model.decoder(
            noise_inputs["time_emb"],
            noise_inputs["atom_type_input"],
            noise_inputs["input_frac_coords"],
            noise_inputs["input_lattice"],
            batch.num_atoms,
            batch.batch,
        )

        is_denovo = noise_inputs["is_denovo"]
        if is_denovo:
            pred_l, pred_x, pred_t = decoder_out
        else:
            pred_l, pred_x = decoder_out

        # Compute coordinate targets
        # Coord-channel (F) deviation from Wallace et al. Eq. 14 (C6):
        #   Lattice + atom-type channels: ε-MSE = ‖pred − rand‖² (ELBO, paper-faithful ✅)
        #   Coord channel: d_log_p_wrapped_normal / √σ_norm — denoising score matching
        #     on the torus (material_dpo.tex remark after eq:dF), NOT ε-MSE. Periodicity
        #     is handled implicitly via mirror-image summation — no explicit wrap_±.
        #     Consequence: βT·(d_ref−d_θ) for coords is NOT an exact log-likelihood
        #     ratio. AUC/ranking is robust; absolute ε̂ is biased when coord dominates
        #     (use lat+type-only ε̂ for low-AUC properties like magmom — P4-1d showed
        #     coord std=2.5, near-zero signal).
        # β bookkeeping (C2): our `beta` is raw; Wallace report β_paper = β·T.
        #   With apply_T=True the σ-arg = β·T·margin, matching their Eq. 14. Already
        #   logged at training start (train_dpo.py "effective σ-arg scale"). No code
        #   change needed.
        from diffcsp.pl_modules.diff_utils import d_log_p_wrapped_normal
        tar_x = (
            d_log_p_wrapped_normal(
                noise_inputs["sigmas_per_atom"] * noise_inputs["rand_x"],
                noise_inputs["sigmas_per_atom"],
            )
            / torch.sqrt(noise_inputs["sigmas_norm_per_atom"])
        )

        # Per-channel denoising errors
        error_lattice = F.mse_loss(
            pred_l, noise_inputs["rand_l"], reduction="none"
        ).mean(dim=(-2, -1))

        error_coord = F.mse_loss(pred_x, tar_x, reduction="none")
        # Aggregate coord error per graph using scatter_mean
        error_coord_flat = error_coord.mean(dim=-1)  # (N_atoms,)
        error_coord_per_graph = scatter_mean(
            error_coord_flat, batch.batch, dim=0, dim_size=batch_size
        )

        result = {
            "error_lattice": error_lattice,
            "error_coord": error_coord_per_graph,
        }

        if is_denovo:
            error_type = F.mse_loss(
                pred_t, noise_inputs["rand_t"], reduction="none"
            )
            error_type_flat = error_type.mean(dim=-1)
            error_type_per_graph = scatter_mean(
                error_type_flat, batch.batch, dim=0, dim_size=batch_size
            )
            result["error_type"] = error_type_per_graph

        return result

    def compute_denoising_error(self, model, batch, times=None):
        """Compute per-channel denoising errors for a batch.

        Standalone version (samples its own noise). Use compute_improvement_scores
        for paired policy/reference comparison with shared noise.
        """
        batch_size = batch.num_graphs
        device = next(model.parameters()).device

        if times is None:
            times = self._sample_timesteps(batch_size, device)

        noise_inputs = self._prepare_noisy_inputs(model, batch, times)
        result = self._forward_with_noise(model, batch, noise_inputs)
        result["times"] = times
        return result

    def compute_improvement_scores(self, batch, times=None, return_per_channel=False):
        """Compute improvement scores for DPO loss.

        I_θ(x) = Σ_z w^(z) * [d_ref^(z) - d_θ^(z)]   (w^(z) constant, default 1.0)

        Policy and reference share identical noise samples for variance reduction.

        Args:
            batch: PyG batch.
            times: Optional fixed timesteps (shared between policy and reference).
            return_per_channel: If True, also return per-channel improvement
                scores as separate tensors (for gradient analysis).

        Returns:
            improvement_scores: Shape (B,). Higher = policy denoises better.
            metrics: Dict with detailed metrics.
            per_channel: (only if return_per_channel=True) Dict mapping
                channel name to weighted improvement tensor with gradient.
        """
        device = next(self.policy.parameters()).device
        batch_size = batch.num_graphs

        if times is None:
            times = self._sample_timesteps(batch_size, device)

        # Pre-compute shared noise inputs ONCE
        noise_inputs = self._prepare_noisy_inputs(self.policy, batch, times)

        # Policy forward (with gradients)
        policy_errors = self._forward_with_noise(self.policy, batch, noise_inputs)

        # Reference forward (no gradients, SAME noise)
        with torch.no_grad():
            ref_errors = self._forward_with_noise(self.reference, batch, noise_inputs)

        # Improvement = reference_error - policy_error
        improvement_lattice = ref_errors["error_lattice"] - policy_errors["error_lattice"]
        improvement_coord = ref_errors["error_coord"] - policy_errors["error_coord"]

        w_lattice = self.w_lattice
        w_coord = self.w_coord
        w_type = self.w_type

        improvement_scores = w_lattice * improvement_lattice + w_coord * improvement_coord

        metrics = {
            "improvement_lattice": improvement_lattice.mean().item(),
            "improvement_coord": improvement_coord.mean().item(),
            "policy_error_lattice": policy_errors["error_lattice"].mean().item(),
            "policy_error_coord": policy_errors["error_coord"].mean().item(),
            "ref_error_lattice": ref_errors["error_lattice"].mean().item(),
            "ref_error_coord": ref_errors["error_coord"].mean().item(),
        }

        if "error_type" in policy_errors:
            improvement_type = ref_errors["error_type"] - policy_errors["error_type"]
            improvement_scores = improvement_scores + w_type * improvement_type
            metrics["improvement_type"] = improvement_type.mean().item()
            metrics["policy_error_type"] = policy_errors["error_type"].mean().item()
            metrics["ref_error_type"] = ref_errors["error_type"].mean().item()

        metrics["improvement_total"] = improvement_scores.mean().item()

        if return_per_channel:
            per_channel = {
                "lattice": w_lattice * improvement_lattice,
                "coord": w_coord * improvement_coord,
            }
            if "error_type" in policy_errors:
                per_channel["type"] = w_type * improvement_type
            return improvement_scores, metrics, per_channel

        return improvement_scores, metrics

    def compute_sft_loss(self, batch, times=None):
        """Compute SFT denoising loss on the policy model.

        Maintains generation quality by penalizing high denoising error
        on winner structures (prevents model collapse).

        Returns:
            sft_loss: Scalar. Average denoising error across all channels.
            metrics: Dict with per-channel errors.
        """
        batch_size = batch.num_graphs
        device = next(self.policy.parameters()).device

        if times is None:
            times = self._sample_timesteps(batch_size, device)

        errors = self.compute_denoising_error(self.policy, batch, times)

        sft_loss = errors["error_lattice"].mean() + errors["error_coord"].mean()
        metrics = {
            "sft_error_lattice": errors["error_lattice"].mean().item(),
            "sft_error_coord": errors["error_coord"].mean().item(),
        }

        if "error_type" in errors:
            sft_loss = sft_loss + errors["error_type"].mean()
            metrics["sft_error_type"] = errors["error_type"].mean().item()

        metrics["sft_loss"] = sft_loss.item()
        return sft_loss, metrics

    def compute_paired_loss(
        self,
        winner_batch,
        loser_batch,
        loss_fn,
        loss_kwargs=None,
        sft_weight=0.0,
        dw_weight_mode="off",
        override_times=None,
        return_grad_components=False,
        mc_t_samples: int = 1,
    ):
        """Compute DPO loss for a preference pair.

        Args:
            winner_batch: PyG batch of preferred structures.
            loser_batch: PyG batch of rejected structures.
            loss_fn: Loss function (standard_dpo_loss or holder_dpo_loss).
            loss_kwargs: Additional kwargs for loss function (beta, gamma, etc.).
            sft_weight: Weight for SFT regularization on winner structures.
            dw_weight_mode: How to weight each pair by its property margin
                |dW|. "off" (default) = unweighted. "inverse" = 1/|dW|, the
                pre-2026-08 behaviour, which UP-weights near-ties. "linear"
                = |dW|. "quadratic" = |dW|^2. Not to be confused with the
                reward margin -- see the note at the weighting site.
            override_times: Pre-specified timesteps (for batch-level adaptive T).
            mc_t_samples: Number of timestep draws averaged per optimizer step
                (C1, Wallace et al. Eq. 11 vs 14). 1 (default) = one draw per
                step, the unbiased Jensen-bound SGD of Eq. 14 — byte-identical
                to historical behavior. >1 averages the improvement scores over
                draws before the loss, approximating the tighter pre-Jensen
                Eq. 11 form log sigma(beta*T*E_t[g]) and reducing gradient
                variance. Mutually exclusive with override_times and with
                per_step_norm != None.

        Returns:
            loss: Scalar loss.
            metrics: Combined metrics dict.
        """
        loss_kwargs = loss_kwargs or {}
        device = next(self.policy.parameters()).device

        # Shared timesteps for fair comparison (respects max_t)
        batch_size = winner_batch.num_graphs
        if override_times is not None:
            times = override_times.to(device)
        else:
            margins = getattr(winner_batch, "margin", None)
            times = self._sample_timesteps(batch_size, device, margins=margins)

        # C1 (mc_t_samples) guards — see docstring.
        if mc_t_samples > 1 and override_times is not None:
            raise ValueError(
                "override_times and mc_t_samples > 1 are mutually exclusive."
            )
        if mc_t_samples > 1 and loss_kwargs.get("per_step_norm") not in (None, "none"):
            raise ValueError(
                "per_step_norm and mc_t_samples > 1 are not supported together."
            )

        # Phase 3.0 Variant B: thread sigma_t = sqrt(1 - alphas_cumprod[t]) into
        # loss_kwargs so holder_dpo_loss can apply schedule-relative normalization.
        # Computed here because times is known and beta_scheduler is accessible.
        # Shape: scalar (mean over batch when mc_t_samples=1, which is B=batch_size
        # independent draws of the same t distribution). Using .mean() ensures a
        # single scale value is passed regardless of batch size, matching the
        # Variant B formula scale = sqrt(sigma_t_bar^2 + eps).
        if loss_kwargs.get("per_step_norm") == "schedule":
            alphas_cumprod_t = self.policy.beta_scheduler.alphas_cumprod[times]
            sigma_t = (1.0 - alphas_cumprod_t) ** 0.5  # shape (B,)
            # Merge as a copy so we don't mutate the caller's dict
            loss_kwargs = dict(loss_kwargs, sigma_t=sigma_t)

        # Compute improvement scores
        if mc_t_samples > 1:
            # C1: average g_theta over mc_t_samples independent t draws within
            # this optimizer step (approximates Eq. 11's E_t inside sigma).
            # Reported metrics come from the last draw (no extra forward pass).
            margins_w = getattr(winner_batch, "margin", None)
            w_scores_list, l_scores_list = [], []
            for _ in range(mc_t_samples):
                t_k = self._sample_timesteps(batch_size, device, margins=margins_w)
                ws_k, winner_metrics = self.compute_improvement_scores(
                    winner_batch, t_k
                )
                ls_k, loser_metrics = self.compute_improvement_scores(
                    loser_batch, t_k
                )
                w_scores_list.append(ws_k)
                l_scores_list.append(ls_k)
            winner_scores = torch.stack(w_scores_list).mean(0)
            loser_scores = torch.stack(l_scores_list).mean(0)
        elif return_grad_components:
            winner_scores, winner_metrics, winner_per_ch = (
                self.compute_improvement_scores(winner_batch, times,
                                                return_per_channel=True)
            )
            loser_scores, loser_metrics, loser_per_ch = (
                self.compute_improvement_scores(loser_batch, times,
                                                return_per_channel=True)
            )
        else:
            winner_scores, winner_metrics = self.compute_improvement_scores(
                winner_batch, times
            )
            loser_scores, loser_metrics = self.compute_improvement_scores(
                loser_batch, times
            )

        # Reference model is pre-encoded in the improvement scores:
        #   I_θ(x, t) = d_ref(x, t) - d_policy(x, t)
        # Passing zeros as reference scores is intentional — the DPO margin
        # reduces to winner_scores - loser_scores, which is correct.

        # DPO loss — per-sample when the pairs are weighted by their |dW|.
        #
        # ⚠️ NAMING: two different things are called "margin" in this codebase.
        #   * winner_batch.margin  = the PROPERTY margin |dW| = |W(win) - W(lose)|,
        #     an attribute of the DATA. That is what is read here.
        #   * "margin" inside the loss = the REWARD margin, winner_scores -
        #     loser_scores, an output of the MODEL.
        # The serialized field keeps its historical name (renaming it would
        # invalidate every .pt on disk), so it is moved into `pair_dw`
        # immediately and the model quantity is never called dw.
        # Verified non-negative by construction (0 negatives in 16,860 pairs,
        # min 0.010), so no abs() is applied.
        pair_dw = getattr(winner_batch, "margin", None)
        if dw_weight_mode != "off" and pair_dw is not None:
            per_sample_loss, loss_metrics = loss_fn(
                policy_winner_scores=winner_scores,
                policy_loser_scores=loser_scores,
                reference_winner_scores=torch.zeros_like(winner_scores),
                reference_loser_scores=torch.zeros_like(loser_scores),
                **loss_kwargs, reduction="none",
            )
            # reshape(-1), not squeeze(): with a batch of 1 (n_pairs % batch
            # size == 1) squeeze() collapses (1,) to a 0-dim scalar. The
            # arithmetic still comes out right, but silently on a different
            # shape, so the edge is removed rather than relied on.
            pair_weights = dw_pair_weights(pair_dw, dw_weight_mode, device)
            loss = (per_sample_loss * pair_weights).mean()
        else:
            loss, loss_metrics = loss_fn(
                policy_winner_scores=winner_scores,
                policy_loser_scores=loser_scores,
                reference_winner_scores=torch.zeros_like(winner_scores),
                reference_loser_scores=torch.zeros_like(loser_scores),
                **loss_kwargs,
            )

        # SFT regularization: keep the model good at denoising winners
        dpo_loss = loss  # save DPO-only loss before adding SFT
        sft_metrics = {}
        sft_loss_tensor = None
        if sft_weight > 0:
            sft_loss_tensor, sft_metrics = self.compute_sft_loss(winner_batch, times)
            loss = dpo_loss + sft_weight * sft_loss_tensor

        # Combine metrics
        metrics = {
            **{f"winner_{k}": v for k, v in winner_metrics.items()},
            **{f"loser_{k}": v for k, v in loser_metrics.items()},
            **loss_metrics,
            **sft_metrics,
        }

        if return_grad_components:
            metrics["_grad_components"] = {
                "winner_per_channel": winner_per_ch,
                "loser_per_channel": loser_per_ch,
                "dpo_loss": dpo_loss,
                "sft_loss": sft_loss_tensor,
            }

        return loss, metrics
