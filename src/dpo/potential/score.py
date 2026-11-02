"""Score a held-out fold with a trained potential → margin cache (CLI).

Writes the EXACT schema that ``dpo.filtering.run_flip_bayes --from_margins``
pools (run_flip_bayes.py:97-111 reads margins/true_mask/cal_idx/n_total),
so Stages II-IV, tau, the report JSON and the figures all come from the
UNMODIFIED incumbent code path.

Differences from the incumbent cache, by construction:
  * margins are the exact logits d_i = f(loser) - f(winner) at beta=1 with
    NO T factor (pass --beta0 1.0 to run_flip_bayes so mu_b = log 1 = 0);
  * d_i is deterministic — mc_var is exactly zero and mc_samples = 1
    (no omega, no K-averaging, no coupled noise).

Usage (fold i scored by the model that excluded it):
    PYTHONNOUSERSITE=1 PYTHONPATH=src python -m dpo.potential.score \
        --pairs_pt data/preference_pairs/epsbias_2026-08/flip00/folds/fold0_denovo_flatness.pt \
        --potential_ckpt checkpoints/hddo_phaseA_flip00_cf5_ex0/potential_final.pt \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --margins_out results/2026-08-12_hddo_phaseA/flip00_cf5/margins_fold0.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dpo.potential.model import load_potential
from dpo.preference.dataset import PreferencePairDataset, collate_preference_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs_pt", required=True)
    ap.add_argument("--potential_ckpt", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--margins_out", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dataset = PreferencePairDataset(args.pairs_pt)
    n_total = len(dataset)
    # same ground-truth read as run_flip_bayes.py:122-124
    meta = torch.load(args.pairs_pt, weights_only=False).get("contamination", {})
    flipped = set(meta.get("flipped_indices", []))
    true_rate = float(meta.get("flip_rate", 0.0))

    model, ckpt = load_potential(
        args.potential_ckpt, args.model_path, device=args.device)
    print(f"[potential.score] {args.potential_ckpt} "
          f"(epoch {ckpt.get('epoch', '?')}) on {n_total} pairs")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_preference_pairs, num_workers=0)
    outs = []
    with torch.no_grad():
        for winner_batch, loser_batch in loader:
            d = model.pair_margins(winner_batch.to(args.device),
                                   loser_batch.to(args.device))
            outs.append(d.double().cpu())
    margins = torch.cat(outs)
    assert margins.numel() == n_total

    cal_idx = np.arange(n_total, dtype=int)
    true_mask = np.array([i in flipped for i in cal_idx], dtype=bool)
    purity = max((margins > 0).double().mean().item(),
                 (margins < 0).double().mean().item())
    print(f"[potential.score] n={n_total} sign purity={purity:.3f} "
          f"true flips={int(true_mask.sum())} ({true_rate:.3f})")

    mo = Path(args.margins_out)
    mo.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "margins": margins,                       # d_i, beta=1, no T
        "mc_var": torch.zeros_like(margins),      # deterministic — exactly 0
        "true_mask": true_mask,
        "cal_idx": cal_idx,
        "n_total": n_total,
        "true_rate": true_rate,
        "noisy_pt": args.pairs_pt,
        "filter_ckpt": args.potential_ckpt,
        "mc_samples": 1,
        "seed": 42,
        "margin_scale": "beta1_noT",              # pool with --beta0 1.0
    }, mo)
    print(f"[potential.score] margins cache -> {mo}")


if __name__ == "__main__":
    main()
