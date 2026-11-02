"""Stages II-IV of flip-aware Hölder-Bayes on a trained checkpoint (CLI).

Parallel-runner to run_filter.py (which is NOT modified): caches held-out
margins from a DPO checkpoint, calibrates (eps, beta_D), calibrates eta, and
computes the 1-D posterior for the flip rate with CI + pair-level tau_i.

Usage:
    python -m dpo.filtering.run_flip_bayes \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --filter_ckpt checkpoints/flipbayes_energy_flip10/denovo_flip_aware_holder_energy/best_model.pt \
        --noisy_pt data/preference_pairs/contaminated/energy/train_denovo_energy_flip10.pt \
        --out_dir results/2026-07-20_flip_aware_holder_bayes/tier1_energy_flip10 \
        --beta0 0.05 --gamma 0.3 --mc_samples 50 --holdout_frac 0.5

Notes:
  * Margins are cached at beta=1 scale (m_bar = T * margin); Stage II estimates
    beta_D on top with prior centered at log(beta0).
  * --holdout_frac draws a seeded random calibration subset. When the
    checkpoint was trained on the full noisy set, this is NOT a true held-out
    set (memorization caveat flagged in the report as "in_sample": true) —
    acceptable for short-epoch runs, to be replaced by cross-fitting.
  * Legacy eps_hat_paper / eps_hat_hard are computed on the SAME cached
    margins (beta0 scale) for a like-for-like comparison.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from dpo.bayes.calibrate import calibrate_beta_eps
from dpo.bayes.posterior import (
    epsilon_posterior,
    epsilon_posterior_marginal,
    pair_flip_probabilities,
)
from dpo.bayes.sandwich import eta_sandwich, sandwich_2d
from dpo.filtering.scoring import score_pairs
from dpo.losses.holder_dpo import (
    estimate_contamination_ratio,
    estimate_contamination_ratio_paper,
)
from dpo.preference.dataset import PreferencePairDataset
from dpo.training.model_utils import load_dpo_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", required=False, help="baseline model dir")
    ap.add_argument("--filter_ckpt", required=False, help="Stage I checkpoint (.pt)")
    ap.add_argument("--noisy_pt", required=False, help="pairs file (baked flips ok)")
    ap.add_argument("--out_dir", required=True)
    # --- cross-fitting support --------------------------
    ap.add_argument("--margins_out", default=None,
                    help="save the cached margins (+true mask/indices) to this "
                         ".pt for later pooling via --from_margins")
    ap.add_argument("--from_margins", default=None,
                    help="comma-separated margin-cache .pt files; skips model "
                         "scoring and runs Stages II-IV on the pooled margins "
                         "(out-of-sample when each cache was scored by the "
                         "other fold's model). Mutually exclusive with "
                         "--model_path/--filter_ckpt/--noisy_pt.")
    # --- channel weights at SCORING time (C6: lat+type-only eps for coord-noisy
    #     / low-AUC properties like magmom; defaults reproduce all-channel margins) ---
    ap.add_argument("--w_lattice", type=float, default=1.0)
    ap.add_argument("--w_coord", type=float, default=1.0,
                    help="coord-channel weight at scoring. 0.0 = lat+type-only "
                         "margin (C6; coord uses score-matching, not an exact "
                         "log-likelihood ratio, and is near-zero signal for magmom).")
    ap.add_argument("--w_type", type=float, default=1.0)
    ap.add_argument("--beta0", type=float, default=0.05,
                    help="pilot beta from Stage I training (prior center)")
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--mc_samples", type=int, default=50)
    ap.add_argument("--holdout_frac", type=float, default=0.5)
    ap.add_argument("--s_b", type=float, default=1.0)
    ap.add_argument("--eps_prior_a", type=float, default=1.0)
    ap.add_argument("--eps_prior_b", type=float, default=4.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    figdir = out_dir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    if args.from_margins:
        if args.model_path or args.filter_ckpt or args.noisy_pt:
            raise SystemExit(
                "--from_margins is mutually exclusive with "
                "--model_path/--filter_ckpt/--noisy_pt"
            )
        # ---- pooled pre-scored margins (cross-fitting path) ---------------
        caches = [torch.load(p, weights_only=False)
                  for p in args.from_margins.split(",")]
        margins = torch.cat([c["margins"].double() for c in caches])
        true_mask = np.concatenate(
            [np.asarray(c["true_mask"], dtype=bool) for c in caches])
        cal_idx = np.concatenate(
            [np.asarray(c["cal_idx"], dtype=int) for c in caches])
        n_total = int(sum(c.get("n_total", len(c["cal_idx"])) for c in caches))
        n_cal = int(margins.numel())
        # pooled true rate from the masks themselves (exact for synthetic data)
        true_rate = float(true_mask.mean()) if true_mask.size else 0.0
        flipped = set(np.nonzero(true_mask)[0].tolist())  # nonempty iff any flips
        sources = [str(p) for p in args.from_margins.split(",")]
        print(f"[flip_bayes] pooled {len(caches)} margin caches: n={n_cal}, "
              f"pooled true rate={true_rate:.4f}")
    else:
        if not (args.model_path and args.filter_ckpt and args.noisy_pt):
            raise SystemExit(
                "either --from_margins or all of "
                "--model_path/--filter_ckpt/--noisy_pt are required"
            )
        sources = None
        # ---- dataset + ground truth (if baked) ----------------------------
        dataset = PreferencePairDataset(args.noisy_pt)
        n_total = len(dataset)
        meta = torch.load(args.noisy_pt, weights_only=False).get("contamination", {})
        flipped = set(meta.get("flipped_indices", []))
        true_rate = float(meta.get("flip_rate", 0.0))

        # ---- calibration subset (seeded) ----------------------------------
        rng = torch.Generator().manual_seed(args.seed)
        perm = torch.randperm(n_total, generator=rng).tolist()
        n_cal = max(10, int(n_total * args.holdout_frac))
        cal_idx = sorted(perm[:n_cal])
        dataset.pairs = [dataset.pairs[i] for i in cal_idx]
        dataset.num_pairs = len(dataset.pairs)
        true_mask = np.array([i in flipped for i in cal_idx], dtype=bool)
        print(f"[flip_bayes] calibration subset: {n_cal}/{n_total} pairs "
              f"(true flips in subset: {true_mask.sum()})")

        # ---- cache margins at beta=1 (m_bar = T * margin) -----------------
        # channel weights applied at scoring time (compute_improvement_scores
        # reads self.w_* at call time, so this re-weights without retraining).
        dpo, _ = load_dpo_checkpoint(
            args.model_path, args.filter_ckpt, device=args.device,
            w_lattice=args.w_lattice, w_coord=args.w_coord, w_type=args.w_type)
        if (args.w_lattice, args.w_coord, args.w_type) != (1.0, 1.0, 1.0):
            print(f"[flip_bayes] scoring channel weights: lat={args.w_lattice} "
                  f"coord={args.w_coord} type={args.w_type}")
        total_T = dpo.policy.beta_scheduler.timesteps
        margins, mc_var = score_pairs(
            dpo, dataset, beta=1.0, apply_T=True, total_T=total_T,
            device=args.device, mc_samples=args.mc_samples,
            batch_size=args.batch_size, return_variance=True,
        )
        margins = margins.double().cpu()
        mc_var = mc_var.double().cpu()
        print(f"[flip_bayes] cached margins: n={margins.numel()}, "
              f"sign purity={max((margins > 0).double().mean().item(), (margins < 0).double().mean().item()):.3f}")
        if args.mc_samples > 1:
            # truth-free MC noise/signal gate (2026-07-25 K-sensitivity finding:
            # noise is misread as flips; flatness at K=1 was 85% noise)
            noise_share = (mc_var.mean() / args.mc_samples
                           / margins.var().clamp_min(1e-12)).item()
            print(f"[flip_bayes] MC noise share of margin variance "
                  f"(sigma2/K / Var(m_bar)): {noise_share:.3f}"
                  + ("  << WARNING: >0.3 — raise mc_samples"
                     if noise_share > 0.3 else ""))

        if args.margins_out:
            mo = Path(args.margins_out)
            mo.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "margins": margins,
                "mc_var": mc_var,  # per-pair single-draw variance (ddof=1)
                "true_mask": true_mask,
                "cal_idx": np.asarray(cal_idx, dtype=int),
                "n_total": n_total,
                "true_rate": true_rate,
                "noisy_pt": args.noisy_pt,
                "filter_ckpt": args.filter_ckpt,
                "mc_samples": args.mc_samples,
                "seed": args.seed,
            }, mo)
            print(f"[flip_bayes] margins cache -> {mo}")

    # ---- Stages II-IV ------------------------------------------------------
    mu_b = math.log(args.beta0)
    cal = calibrate_beta_eps(
        margins, gamma=args.gamma, mu_b=mu_b, s_b=args.s_b,
        a_eps=args.eps_prior_a, b_eps=args.eps_prior_b, seed=args.seed,
    )
    eta1 = eta_sandwich(margins, cal.eps_tilde, cal.b_hat, gamma=args.gamma,
                        seed=args.seed)
    # Same grid_n for both posteriors so downstream tools can join them.
    grid_n = 1501
    post_cond = epsilon_posterior(
        margins, cal.b_hat, eta1.eta_hat, gamma=args.gamma,
        a_eps=args.eps_prior_a, b_eps=args.eps_prior_b, grid_n=grid_n,
    )
    sw2 = sandwich_2d(margins, cal.eps_tilde, cal.b_hat, gamma=args.gamma)
    post_marg = epsilon_posterior_marginal(
        margins, cal.b_hat, sw2.eta_hat, gamma=args.gamma, sd_b=sw2.sd_b,
        mu_b=mu_b, s_b=args.s_b,
        a_eps=args.eps_prior_a, b_eps=args.eps_prior_b, grid_n=grid_n,
    )
    tau = pair_flip_probabilities(margins, cal.b_hat, post_marg)

    # ---- legacy estimators on the same cache ------------------------------
    legacy_scores = (args.beta0 * margins).float()
    eps_paper = estimate_contamination_ratio_paper(legacy_scores)
    eps_hard = estimate_contamination_ratio(legacy_scores)

    # ---- tau AUC vs ground truth (if available) ---------------------------
    tau_auc = None
    if true_mask.any() and (~true_mask).any():
        pos = tau[torch.from_numpy(true_mask)]
        neg = tau[torch.from_numpy(~true_mask)]
        tau_auc = (pos[:, None] > neg[None, :]).double().mean().item()

    report = {
        "config": vars(args),
        "n_total": n_total,
        "n_cal": n_cal,
        # scoring-mode runs calibrate on a subset of the TRAINING pairs
        # (memorization caveat); --from_margins pooled caches are out-of-sample
        # when each fold was scored by the other fold's model
        "in_sample": args.from_margins is None,
        "margin_sources": sources,
        "true_flip_rate": true_rate,
        "stage2": {
            "eps_tilde": cal.eps_tilde, "beta_hat": cal.beta_hat,
            "b_hat": cal.b_hat, "converged": cal.converged,
            "margin_sign_purity": cal.margin_sign_purity,
            "boundary_eps": cal.boundary_eps,
        },
        "stage3": {
            "eta_1d": eta1.eta_hat, "used_bootstrap": eta1.used_bootstrap,
            "eta_2d": sw2.eta_hat, "sd_b": sw2.sd_b,
            "corr_eps_b": sw2.corr_eps_b,
        },
        "stage4_conditional": {
            "eps_mean": post_cond.eps_mean, "ci": [post_cond.ci_low, post_cond.ci_high],
            "eps_upper_one_sided": post_cond.eps_upper,
            "covers_truth": (post_cond.ci_low <= true_rate <= post_cond.ci_high)
            if true_rate > 0 or flipped else None,
        },
        "stage4_marginalized": {
            "eps_mean": post_marg.eps_mean, "ci": [post_marg.ci_low, post_marg.ci_high],
            "eps_upper_one_sided": post_marg.eps_upper,
            "covers_truth": (post_marg.ci_low <= true_rate <= post_marg.ci_high)
            if true_rate > 0 or flipped else None,
            "expected_flips": post_marg.expected_flips,
        },
        "legacy": {"eps_paper": eps_paper, "eps_hard": eps_hard},
        "tau_auc_vs_truth": tau_auc,
    }
    with open(out_dir / "flip_bayes_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    # posterior + tau tables — one CSV per posterior, each with its grid column
    np.savetxt(
        out_dir / "posterior.csv",
        np.column_stack([post_marg.grid.numpy(), post_marg.density.numpy()]),
        delimiter=",", header="eps,density_marginalized",
        comments="",
    )
    np.savetxt(
        out_dir / "posterior_conditional.csv",
        np.column_stack([post_cond.grid.numpy(), post_cond.density.numpy()]),
        delimiter=",", header="eps,density_conditional",
        comments="",
    )
    np.savetxt(
        out_dir / "tau_pairs.csv",
        np.column_stack([np.array(cal_idx), margins.numpy(), tau.numpy(),
                         true_mask.astype(int)]),
        delimiter=",", header="orig_index,margin,tau_flip_prob,true_flip",
        comments="",
    )

    # figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(post_marg.grid, post_marg.density, lw=2, label="marginalized (2-D)")
    ax.plot(post_cond.grid, post_cond.density, lw=1.5, ls="--", label="conditional (1-D)")
    if true_rate > 0 or flipped:
        ax.axvline(true_rate, color="k", ls=":", label=f"truth {true_rate:.2f}")
    ax.axvline(eps_paper, color="tab:red", ls="-.", alpha=0.7,
               label=rf"legacy $\hat\epsilon_{{paper}}$={eps_paper:.3f}")
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel("posterior density")
    ax.set_title(f"flip-rate posterior (n_cal={n_cal}, K={args.mc_samples}, "
                 rf"$\gamma$={args.gamma})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"fig_posterior.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({k: v for k, v in report.items()
                      if k in ("stage2", "stage3", "stage4_marginalized",
                               "legacy", "tau_auc_vs_truth")}, indent=2))
    print(f"[flip_bayes] report -> {out_dir / 'flip_bayes_report.json'}")


if __name__ == "__main__":
    main()
