"""Argument parser for the DPO training entrypoint (python -m dpo.training.train_dpo)."""
import argparse


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser for DPO training.

    Kept separate from train_dpo.py so the (long) flag definitions do not
    bloat the training module. main() calls build_parser().parse_args().
    """
    parser = argparse.ArgumentParser(description="DPO fine-tuning for DiffCSP")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--pairs_dir", required=True)
    parser.add_argument("--mode", required=True, choices=["csp", "denovo"])
    parser.add_argument("--loss_type", default="holder_dpo",
                        choices=["standard_dpo", "holder_dpo", "h_dpo", "r_h_dpo",
                                 "flip_aware_holder"])
    # --- flip_aware_holder only (ignored for other loss types) --------------
    parser.add_argument("--flip_eps_init", type=float, default=0.05,
                        help="[flip_aware_holder] initial flip-rate eps for the "
                             "trainable eps(a)=sigmoid(a)/2 parameter (Stage I).")
    parser.add_argument("--eps_lr", type=float, default=None,
                        help="[flip_aware_holder] learning rate for the eps "
                             "parameter (default: same as --lr).")
    parser.add_argument("--eps_prior_a", type=float, default=1.0,
                        help="[flip_aware_holder] Beta prior a for 2*eps.")
    parser.add_argument("--eps_prior_b", type=float, default=4.0,
                        help="[flip_aware_holder] Beta prior b for 2*eps.")
    parser.add_argument("--freeze_eps", action="store_true",
                        help="[flip_aware_holder] keep eps fixed at "
                             "--flip_eps_init (ablation: loss change only).")
    parser.add_argument("--property", default="magmom")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--gradient_clip", type=float, default=1.0)
    parser.add_argument("--sft_weight", type=float, default=0.0,
                        help="Weight for SFT regularization on winners (0=disabled, default). "
                             "Recent experiments (2026-05+) run with sft_weight=0.0; set "
                             "explicitly (e.g. 0.5) to re-enable SFT regularization, which "
                             "guards against drift collapse at high β (see Phase 1 H1 sweep).")
    parser.add_argument("--save_dir", default="checkpoints/dpo_finetuned")
    parser.add_argument("--wandb_project", default="diffcsp-dpo")
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_every", type=int, default=0,
                        help="Compute Win Rate every N epochs (0=disabled)")
    parser.add_argument("--eval_schedule", type=str, default=None,
                        help="Comma-separated eval epochs (e.g. '1,3,5,9,19,29,...'). "
                             "Overrides --eval_every for listed epochs, "
                             "falls back to eval_every for unlisted epochs.")
    parser.add_argument("--eval_num_samples", type=int, default=500,
                        help="Number of structures for Win Rate evaluation")
    parser.add_argument("--eval_property", default=None,
                        help="Property for Win Rate eval (defaults to --property)")
    parser.add_argument("--relax_eval", type=lambda x: x.lower() == "true",
                        default=False,
                        help="Relax generated structures before Win Rate scoring "
                             "(eliminates train/eval mismatch for relaxed pairs). "
                             "Adds ~1 s/structure. Default: False.")
    parser.add_argument("--max_t", type=int, default=None,
                        help="Max timestep for DPO noise (None=full schedule 1000). "
                             "Controls noise level: lower=subtle, higher=destroyed.")
    parser.add_argument("--flip_rate", type=float, default=0.0,
                        help="Fraction of training pairs to flip (0.0-0.5). "
                             "Phase 2A: inject label noise for robustness testing.")
    parser.add_argument("--n_pairs", type=int, default=None,
                        help="Limit training set to N randomly sampled pairs (seed=--seed). "
                             "None=use full training set.")
    parser.add_argument("--dpo_pairs_file", type=str, default=None,
                        help="Path to a pre-baked Case (i) contaminated train .pt (built by "
                             "dpo.preference.contaminate). Overrides the train_<mode>_<prop>.pt "
                             "derived from --pairs_dir; flips are read from the file's "
                             "contamination metadata. Requires --flip_rate 0.0. The val split "
                             "still comes from --pairs_dir (clean).")
    parser.add_argument("--adaptive_t", action="store_true",
                        help="Sample T based on pair margin (per-sample). "
                             "Requires stratified pairs.")
    parser.add_argument("--curriculum", action="store_true",
                        help="Curriculum: start with large-margin pairs, "
                             "gradually add smaller margins.")
    parser.add_argument("--curriculum_schedule", type=str, default="50,100",
                        help="Epoch boundaries for curriculum stages (default: 50,100)")
    parser.add_argument("--dw_weight_mode", type=str, default="off",
                        choices=["off", "inverse", "linear", "quadratic"],
                        help="Weight each pair's DPO loss by its PROPERTY "
                             "margin |dW| (NOT the reward margin). "
                             "off: unweighted (default). "
                             "inverse: 1/|dW| -- UP-weights near-ties, the "
                             "pre-2026-08 behaviour of --margin_weight. "
                             "linear: |dW|. quadratic: |dW|^2.")
    parser.add_argument("--margin_weight", action="store_true",
                        help="DEPRECATED alias for --dw_weight_mode inverse. "
                             "Ignored if --dw_weight_mode is set.")
    parser.add_argument("--batch_adaptive_t", action="store_true",
                        help="Batch-level adaptive T: group pairs by stratum, "
                             "assign T range per batch. Requires stratified pairs.")
    parser.add_argument("--w_lattice", type=float, default=1.0,
                        help="Weight for lattice channel in DPO improvement "
                             "score. Default 1.0. Lower values (e.g. 0.25) "
                             "reduce lattice gradient to prevent explosion.")
    parser.add_argument("--w_coord", type=float, default=1.0,
                        help="Weight for coordinate channel. Default 1.0.")
    parser.add_argument("--w_type", type=float, default=1.0,
                        help="Weight for atom type channel. Default 1.0.")
    parser.add_argument("--sft_checkpoint", type=str, default=None,
                        help="Path to SFT checkpoint (best_model.pt) for "
                             "two-stage DPO. Loads as both policy init and "
                             "reference model. Overrides --model_path for "
                             "model weights (but still uses model_path for "
                             "Hydra config and scalers).")
    parser.add_argument("--policy_checkpoint", type=str, default=None,
                        help="Path to checkpoint to load into policy only. "
                             "Reference model stays as base DiffCSP. "
                             "Use for C4: SFT-warmed policy + base π_ref.")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to DPO checkpoint to resume training from. "
                             "Loads policy state dict, optimizer state, and "
                             "start epoch. Reference model stays as baseline.")
    parser.add_argument("--apply_T", type=lambda x: x.lower() == "true", default=True,
                        help="If True (default), multiply margin by T (diffusion horizon) "
                             "before β·margin in both the DPO loss and the ε̂ diagnostic. "
                             "Reproduces the paper's σ-arg scale β·T·g_θ(t) "
                             "(material_dpo.tex line 316-321). Validated to improve win "
                             "rate stability. Set --apply_T False only to reproduce "
                             "v1.2-diag-log byte-identical results.")
    parser.add_argument("--mc_t_samples", type=int, default=1,
                        help="Timestep draws averaged per optimizer step (1=current "
                             "default, Eq. 14 single-draw SGD; >1 approximates Eq. 11 "
                             "and reduces gradient variance). Incompatible with "
                             "--batch_adaptive_t and per_step_norm.")
    return parser
