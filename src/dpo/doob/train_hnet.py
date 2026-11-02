"""A-3 CLI: regress h_omega onto exp(-f_hat(X)) over the trajectory bank (eq. 20).

    min_omega  E_{t,(M_t,X) ~ P_ref} [ { h_omega(M_t, t, c) - e^{-f_hat(X,c)} }^2 ]

Data: the A-2 bank (dpo.doob.record_trajectories shards). Each recorded state
is a ready-made minibatch -- batch_size trajectories at one common t -- so an
epoch is one shuffled pass over all (shard, record) pairs.

Targets: f_hat is evaluated ONCE on the final structures X (continuous types
argmax'd to Long, lattice matrices converted to lengths/angles -- the same
conversion the generation harness applies before scoring), then CENTERED over
the train bank before exponentiation. f is only identified up to an additive
constant (review R6), so centering is a pure reparameterization that tames the
exp; h-ratios and grad log h are shift-invariant. The center is stored in the
checkpoint for the record.

Loss: plain squared error on h = exp(g) (the note's eq. 20, first-choice
design; heavy tails are a known concern -- measure before changing).

Endpoint smoke: as t -> T predictions must flatten to a
constant, as t -> 0 they must approach the target (note 6.2). Reported per
epoch as correlation(pred, target) within coarse t-bins, plotted at the end.

Usage (after Q2 fixes the potential checkpoint):
    PYTHONNOUSERSITE=1 PYTHONPATH=src python -m dpo.doob.train_hnet \
        --bank_dir data/hddo_trajectories/2026-08-15_bank_v1/train_seed42 \
        --val_dir  data/hddo_trajectories/2026-08-15_bank_v1/val_seed43 \
        --potential_ckpt <Q2-approved f_hat .pt> \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --out_dir checkpoints/hddo_hnet_v1
"""
import argparse
import glob
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from dpo.doob.model import HValueNet, save_hnet


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def load_bank(bank_dir: str) -> list[dict]:
    """Load shards into a flat list of minibatch dicts (CPU tensors).

    Each element: {"t", "frac_coords", "lattices", "atom_types", "num_atoms",
    "batch", "traj_indices"} -- one recorded state = one minibatch. The final
    (t=0) states are NOT included (eq. 20 samples t from the diffusion range;
    pass them explicitly via targets_from_finals for scoring only).
    """
    out = []
    shards = sorted(glob.glob(str(Path(bank_dir) / "shard_*.pt")))
    assert shards, f"no shards under {bank_dir}"
    for p in shards:
        s = torch.load(p, weights_only=False)
        num_atoms = s["num_atoms"]
        node2graph = torch.repeat_interleave(
            torch.arange(num_atoms.numel()), num_atoms)
        for r in s["records"]:
            out.append({
                "t": int(r["t"]),
                "frac_coords": r["frac_coords"],
                "lattices": r["lattices"],
                "atom_types": r["atom_types"],
                "num_atoms": num_atoms,
                "batch": node2graph,
                "traj_indices": s["traj_indices"],
            })
    return out


def final_states(bank_dir: str) -> list[dict]:
    """Final structures X per shard, as clean-crystal batches for f_hat."""
    from dpo.generation.generate_structures import lattices_to_params_shape

    out = []
    for p in sorted(glob.glob(str(Path(bank_dir) / "shard_*.pt"))):
        s = torch.load(p, weights_only=False)
        f = s["final"]
        lengths, angles = lattices_to_params_shape(f["lattices"])
        out.append({
            "frac_coords": f["frac_coords"] % 1.0,
            "atom_types": f["atom_types"].argmax(dim=-1) + 1,   # Long, 1..100
            "lengths": lengths,
            "angles": angles,
            "num_atoms": s["num_atoms"],
            "batch": torch.repeat_interleave(
                torch.arange(s["num_atoms"].numel()), s["num_atoms"]),
            "traj_indices": s["traj_indices"],
        })
    return out


def compute_targets(bank_dir: str, potential, device: str) -> torch.Tensor:
    """f_hat(X) per trajectory index (UNcentered), shape (n_traj,)."""
    import types as _types

    vals = {}
    with torch.no_grad():
        for fb in final_states(bank_dir):
            b = _types.SimpleNamespace(
                frac_coords=fb["frac_coords"].to(device),
                atom_types=fb["atom_types"].to(device),
                lengths=fb["lengths"].to(device),
                angles=fb["angles"].to(device),
                num_atoms=fb["num_atoms"].to(device),
                batch=fb["batch"].to(device),
            )
            f = potential(b).double().cpu()
            for i, idx in enumerate(fb["traj_indices"]):
                vals[int(idx)] = float(f[i])
    n = max(vals) + 1
    assert len(vals) == n, "trajectory indices must be dense"
    return torch.tensor([vals[i] for i in range(n)], dtype=torch.float64)


def _epoch(net, batches, targets_w, device, opt=None,
           tbin_edges=(0, 250, 500, 750, 1001), objective="linear"):
    """One pass; returns (mse, per-bin correlation dict). opt=None => eval.

    objective: "linear" = eq. (20) as written, MSE on h = exp(g) (estimand
    E[w|M_t]); "log" = MSE on g against log w (estimand exp E[log w|M_t] --
    Jensen-shifted).
    """
    training = opt is not None
    net.train(training)
    se_sum = n_sum = 0.0
    bins = {i: ([], []) for i in range(len(tbin_edges) - 1)}
    for mb in batches:
        t_vec = torch.full((mb["num_atoms"].numel(),), mb["t"],
                           dtype=torch.long, device=device)
        with torch.set_grad_enabled(training):
            g = net(t_vec, mb["atom_types"].to(device),
                    mb["frac_coords"].to(device), mb["lattices"].to(device),
                    mb["num_atoms"].to(device), mb["batch"].to(device))
            w = targets_w[mb["traj_indices"]].to(device).float()
            if objective == "log":
                loss = ((g - w.clamp_min(1e-30).log()) ** 2).mean()
            else:
                loss = ((g.exp() - w) ** 2).mean()
        if training:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        se_sum += loss.item() * w.numel()
        n_sum += w.numel()
        k = next(i for i in range(len(tbin_edges) - 1)
                 if tbin_edges[i] <= mb["t"] < tbin_edges[i + 1])
        # Correlate in LOG space always. A linear-space correlation is
        # dominated by the largest few targets -- w spans 12 decades on human
        # labels and 17-19 on function labels, where it read 0.06 while the
        # log-space correlation was 0.80 (2026-08-16: that reading caused a
        # false "h failed to train" diagnosis).
        bins[k][0].extend(g.detach().cpu().tolist())
        bins[k][1].extend(w.clamp_min(1e-30).log().cpu().tolist())
    corr = {}
    for k, (p, w) in bins.items():
        if len(p) > 2 and np.std(p) > 0 and np.std(w) > 0:
            name = f"t{tbin_edges[k]}-{tbin_edges[k+1]-1}"
            corr[name] = float(np.corrcoef(p, w)[0, 1])
            # ⚠️ Report the OLS SLOPE of g on log w alongside the correlation
            # Correlation is scale-blind: a perfectly
            # ordered but halved g has r = 1 and slope 0.5. A-4's shrinkage
            # (slope 0.45 at r ~ 0.8) went undetected for exactly this reason,
            # and slope 1 is what the identity h_0 = w actually requires.
            corr[f"{name}:slope"] = float(np.polyfit(w, p, 1)[0])
    return se_sum / n_sum, corr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank_dir", required=True)
    ap.add_argument("--val_dir", required=True)
    ap.add_argument("--potential_ckpt", required=True,
                    help="trained f_hat (Q2-approved choice)")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--objective", choices=("linear", "log"), default="linear",
                    help="linear = eq.(20) MSE on h; log = MSE on g vs log w "
                         "(Jensen-shifted estimand)")
    ap.add_argument("--f_scale", type=float, default=1.0,
                    help="Temperature on the tilt target: w = exp(-c*(f-center)). "
                         "1.0 = the exponential tilt as defined (eq. 18). Use it "
                         "ONLY to equalize the SPREAD of two f_hat's when comparing "
                         "training losses -- a loss that produces narrower margins "
                         "tilts less hard for reasons that have nothing to do with "
                         "its robustness (2026-08-16 P3 control).")
    ap.add_argument("--f_scale_to_std", type=float, default=None,
                    help="Set --f_scale automatically so f_hat's spread on the "
                         "TRAIN bank equals this value (c = target/f_train.std()). "
                         "Use it to make arms trained on different data comparable: "
                         "their f_hat spreads differ (8.43/10.24/8.91/6.66 across "
                         "the 08-16 arms) and tilt strength is exp(-f), so without "
                         "it a spread difference reads as a quality difference "
                         "(that is what P3 measured). Overrides --f_scale.")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[hnet.train] out_dir: {out_dir.resolve()}  (git {_git_sha()})")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # -- targets: f_hat on finals, centered over the TRAIN bank ------------
    from dpo.potential.model import load_potential

    potential, _ = load_potential(args.potential_ckpt, args.model_path,
                                  device=args.device)
    f_train = compute_targets(args.bank_dir, potential, args.device)
    f_val = compute_targets(args.val_dir, potential, args.device)
    center = float(f_train.mean())
    if args.f_scale_to_std is not None:
        # computed here, not by the caller, so an unattended dependency chain
        # never has to stop for a manual measurement between f and h
        args.f_scale = args.f_scale_to_std / float(f_train.std())
        print(f"[hnet.train] f_scale_to_std {args.f_scale_to_std:g}: "
              f"bank std {float(f_train.std()):.4f} -> c = {args.f_scale:.4f}")
    c = args.f_scale
    w_train = (-c * (f_train - center)).exp()
    w_val = (-c * (f_val - center)).exp()
    del potential
    print(f"[hnet.train] targets: train n={f_train.numel()} f range "
          f"[{f_train.min():.2f},{f_train.max():.2f}] center {center:.3f} "
          f"std {f_train.std():.3f} f_scale {c:g}; "
          f"w range [{w_train.min():.3g},{w_train.max():.3g}]")

    train_b = load_bank(args.bank_dir)
    val_b = load_bank(args.val_dir)
    print(f"[hnet.train] minibatches: train {len(train_b)}, val {len(val_b)}")

    net = HValueNet.from_base_model(args.model_path, device=args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)

    config = {**vars(args), "git_sha": _git_sha(), "f_center": center,
              "n_train_traj": int(f_train.numel()), "n_val_traj": int(f_val.numel())}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    history = []
    rng = random.Random(args.seed)
    for ep in range(args.epochs):
        t0 = time.time()
        order = list(range(len(train_b)))
        rng.shuffle(order)
        tr_mse, _ = _epoch(net, [train_b[i] for i in order], w_train,
                           args.device, opt=opt, objective=args.objective)
        with torch.no_grad():
            va_mse, va_corr = _epoch(net, val_b, w_val, args.device, opt=None,
                                     objective=args.objective)
        row = {"epoch": ep, "train_mse": tr_mse, "val_mse": va_mse,
               "val_corr_by_tbin": va_corr, "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(f"[hnet.train] ep{ep:03d} train {tr_mse:.5g} val {va_mse:.5g} "
              f"corr {va_corr} ({row['sec']}s)")
        if (ep + 1) % args.save_every == 0 or ep == args.epochs - 1:
            save_hnet(net, out_dir / f"hnet_epoch{ep:03d}.pt", epoch=ep, config=config)

    save_hnet(net, out_dir / "hnet_final.pt", epoch=args.epochs - 1, config=config)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    # -- endpoint smoke figure ---------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot([h["epoch"] for h in history], [h["train_mse"] for h in history], label="train")
    axes[0].plot([h["epoch"] for h in history], [h["val_mse"] for h in history], label="val")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("MSE on h"); axes[0].set_yscale("log")
    axes[0].legend(); axes[0].set_title("eq.(20) regression")
    last = history[-1]["val_corr_by_tbin"]
    axes[1].bar(range(len(last)), list(last.values()))
    axes[1].set_xticks(range(len(last)), list(last.keys()), rotation=20, fontsize=7)
    axes[1].set_ylabel("corr(h_pred, target)")
    axes[1].set_title("endpoint check: high corr at small t,\n~0 at t->T (h_T const)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_hnet_training.{ext}", dpi=150)
    print(f"[hnet.train] final -> {out_dir / 'hnet_final.pt'}")


if __name__ == "__main__":
    main()
