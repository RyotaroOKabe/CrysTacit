"""Stage-I training of the H-DDO potential on preference pairs (CLI).

Direct SGD on the empirical flip-aware Hölder loss within the parameterized
tilt family (the note's §4.1 sanctions this in place of KL-mirror/DA):

    d_i  = f(x^loser) - f(x^winner)          exact terminal DPO logit
    r_i  = sigmoid(d_i)                       beta=1, NO T factor (Stage II
                                              calibrates e^b with mu_b = 0)
    q_i  = eps + (1 - 2 eps) r_i              flip channel, eps = sigmoid(a)/2
    loss = mean l_gamma(q_i) - log pi_eps(eps)/n  [+ lambda_kl * KL_SNIS]

The loss pieces are IMPORTED from dpo.losses.flip_aware_holder — no
re-implementation, so any difference vs the incumbent filter comes from the
margin, not from a second loss implementation.

Baseline arm (--bt_baseline): plain Bradley-Terry -log sigmoid(d), no flip
channel, no Hölder — the "exact margin × plain loss" cell of the 2x2
attribution table.

Usage (one fold of the crossfit):
    PYTHONNOUSERSITE=1 PYTHONPATH=src python -m dpo.potential.train \
        --pairs_pt data/preference_pairs/epsbias_2026-08/flip00/folds/train_ex0_denovo_flatness.pt \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --out_dir checkpoints/hddo_phaseA_flip00_cf5_ex0 \
        --gamma 0.3 --epochs 100 --lr 1e-4 --wd 1e-4 --seed 42
"""
import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dpo.losses.flip_aware_holder import (
    eps_from_raw,
    flip_channel,
    log_prior_eps_beta,
    normalized_dpd_loss,
)
from dpo.potential.model import CrystalPotential, save_potential
from dpo.preference.dataset import PreferencePairDataset, collate_preference_pairs


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def _kl_snis(model, ref_batches, lam: float) -> torch.Tensor:
    """SNIS estimate of KL(Q_f || P_ref) over a reference sample bank.

    KL = -E_{Q_f}[f] - log Z_f,  Z_f = E_{P_ref}[exp(-f)]
    with self-normalized weights w_j ∝ exp(-f_j) over the bank.
    """
    fs = torch.cat([model(b) for b in ref_batches])
    logZ = torch.logsumexp(-fs, dim=0) - torch.log(
        torch.tensor(float(fs.numel()), device=fs.device))
    w = torch.softmax(-fs, dim=0)
    kl = -(w * fs).sum() - logZ
    return lam * kl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs_pt", required=True)
    ap.add_argument("--model_path", required=True,
                    help="Hydra run dir of the base DiffCSP (decoder init + config)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gamma", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--eps_prior_a", type=float, default=1.0)
    ap.add_argument("--eps_prior_b", type=float, default=4.0)
    ap.add_argument("--bt_baseline", action="store_true",
                    help="plain -log sigmoid(d): no flip channel, no Hölder "
                         "(attribution-decomposition arm)")
    ap.add_argument("--scratch", action="store_true",
                    help="random re-init of the decoder (vs pretrained copy)")
    ap.add_argument("--lambda_kl", type=float, default=0.0)
    ap.add_argument("--ref_bank", default=None,
                    help=".pt with {'pairs': [...]} or a plain crystal list; "
                         "required when --lambda_kl > 0")
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[potential.train] out_dir: {out_dir.resolve()}  (git {_git_sha()})")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset = PreferencePairDataset(args.pairs_pt)
    n_total = len(dataset)
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        generator=gen, collate_fn=collate_preference_pairs,
                        num_workers=0)
    print(f"[potential.train] {n_total} pairs from {args.pairs_pt}")

    model = CrystalPotential.from_base_model(
        args.model_path, scratch=args.scratch, device=args.device)

    params = [{"params": model.parameters()}]
    eps_a = None
    if not args.bt_baseline:
        # init at the prior mean: 2 eps ~ Beta(a, b) => eps0 = a / (2 (a + b))
        eps0 = args.eps_prior_a / (2.0 * (args.eps_prior_a + args.eps_prior_b))
        a0 = float(np.log(2.0 * eps0 / (1.0 - 2.0 * eps0)))
        eps_a = torch.nn.Parameter(torch.tensor(a0, device=args.device))
        # eps gets its own group without weight decay
        params.append({"params": [eps_a], "weight_decay": 0.0})
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    if args.lambda_kl > 0 and not args.ref_bank:
        raise SystemExit("--lambda_kl > 0 requires --ref_bank")
    ref_batches = None
    if args.lambda_kl > 0:
        bank = torch.load(args.ref_bank, weights_only=False)
        crystals = ([p["winner_crystal"] for p in bank["pairs"]]
                    if isinstance(bank, dict) and "pairs" in bank else bank)
        from torch_geometric.data import Batch
        datas = [PreferencePairDataset._crystal_to_data(c) for c in crystals]
        ref_batches = [
            Batch.from_data_list(datas[i:i + args.batch_size]).to(args.device)
            for i in range(0, len(datas), args.batch_size)
        ]
        print(f"[potential.train] SNIS-KL bank: {len(datas)} structures, "
              f"lambda={args.lambda_kl}")

    config = {**vars(args), "git_sha": _git_sha(), "margin_scale": "beta1_noT"}
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)

    history = []
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        agg = {"loss": 0.0, "acc": 0.0, "d_abs": 0.0, "n": 0}
        for winner_batch, loser_batch in loader:
            winner_batch = winner_batch.to(args.device)
            loser_batch = loser_batch.to(args.device)
            d = model.pair_margins(winner_batch, loser_batch)

            if args.bt_baseline:
                loss = F.softplus(-d).mean()  # -log sigmoid(d)
            else:
                eps = eps_from_raw(eps_a)
                q = flip_channel(torch.sigmoid(d), eps)
                loss = normalized_dpd_loss(q, args.gamma).mean()
                loss = loss - log_prior_eps_beta(
                    eps, args.eps_prior_a, args.eps_prior_b) / n_total
            if ref_batches is not None:
                loss = loss + _kl_snis(model, ref_batches, args.lambda_kl)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            bs = d.numel()
            agg["loss"] += loss.item() * bs
            agg["acc"] += (d > 0).float().sum().item()
            agg["d_abs"] += d.abs().sum().item()
            agg["n"] += bs

        row = {
            "epoch": epoch,
            "loss": agg["loss"] / agg["n"],
            "reward_accuracy": agg["acc"] / agg["n"],
            "mean_abs_d": agg["d_abs"] / agg["n"],
            "eps": float(eps_from_raw(eps_a).item()) if eps_a is not None else None,
            "sec": round(time.time() - t0, 1),
        }
        history.append(row)
        print(f"[potential.train] ep{epoch:03d} loss={row['loss']:.5f} "
              f"acc={row['reward_accuracy']:.3f} |d|={row['mean_abs_d']:.3f} "
              f"eps={row['eps']} ({row['sec']}s)")

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_potential(
                model, out_dir / f"potential_epoch{epoch:03d}.pt",
                epoch=epoch,
                eps_a=float(eps_a.item()) if eps_a is not None else None,
                config=config)

    # fixed-epoch convention (locked lesson: never mix best-epoch across folds)
    save_potential(model, out_dir / "potential_final.pt",
                   epoch=args.epochs - 1,
                   eps_a=float(eps_a.item()) if eps_a is not None else None,
                   config=config)
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[potential.train] final -> {out_dir / 'potential_final.pt'}")


if __name__ == "__main__":
    main()
