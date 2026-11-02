"""A-2 CLI: build the (M_t, t, X) reference-trajectory bank for h_omega.

Generates de novo structures from the frozen P_ref with the SAME condition
construction as the deployed generation harness (DeNovoSampleDataset seeded
identically, batch_size/step_lr defaults = the harness values 50 / 5e-6) and
records K uniformly-subsampled timesteps per batch via
``dpo.doob.reference_sampler.sample_with_trajectory``.

Timestep choice uses a SEPARATE python Random stream (keyed on seed and batch
index), so torch's RNG stream is untouched: the generated X's are bit-identical
to what the plain sampler would produce for the same (seed, batch_size) under
the determinism flags.

Determinism (locked §6): use_deterministic_algorithms / cudnn flags are set
here at import-time-equivalent (before any CUDA op); CUBLAS_WORKSPACE_CONFIG
must be exported BEFORE python starts -- warned about if missing, exactly like
scripts/run_gen_deterministic.py.

Output layout (out_dir):
    manifest.json                run provenance (args, git sha, torch, T)
    conditions.json              num_atoms per trajectory index
    shard_0000.pt ...            one shard per batch:
        {"batch_index", "traj_indices", "num_atoms",
         "final":   {"frac_coords", "atom_types" (N,100), "lattices"},
         "records": [{"t", "frac_coords", "lattices", "atom_types"}, ...]}

Usage (GPU):
    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1 PYTHONPATH=src python \
        -m dpo.doob.record_trajectories \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --out_dir data/hddo_trajectories/2026-08-15_bank_v1/train_seed42 \
        --num_traj 2000 --k_timesteps 16 --seed 42
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# PROJECT CONVENTION (since 2026-06-15, commit 63dc9f8; ruled in locked §4 on
# 2026-08-15): every GPU generation/training entry point forces the cuBLASLt
# backend -- the deployed harness (gen_paired_unconstrained.py) that produced
# G0 and all paired batches runs on it, so the A-4 sampler and this bank must
# too for bit-parity with those baselines. The LD_LIBRARY_PATH guard in the
# job script is the second, independent layer of the same defense.
if torch.cuda.is_available():
    torch.backends.cuda.preferred_blas_library("cublaslt")

from torch_geometric.data import DataLoader  # noqa: E402  (harness parity)

from dpo.doob.reference_sampler import sample_with_trajectory  # noqa: E402
from dpo.generation.generate_structures import (  # noqa: E402
    DeNovoSampleDataset,
    load_model,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", required=True,
                    help="Hydra run dir of the frozen reference DiffCSP")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_traj", type=int, default=2000)
    ap.add_argument("--k_timesteps", type=int, default=16,
                    help="recorded timesteps per batch (uniform, no repeat)")
    ap.add_argument("--batch_size", type=int, default=50,
                    help="harness value; part of the determinism contract")
    ap.add_argument("--step_lr", type=float, default=5e-6,
                    help="harness value (deployed P_ref)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if cfg not in (":4096:8", ":16:8"):
        print(f"WARNING: CUBLAS_WORKSPACE_CONFIG={cfg!r}; set ':4096:8' "
              f"before python starts for full determinism (locked §6).",
              file=sys.stderr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[doob.record] out_dir: {out_dir.resolve()}  (git {_git_sha()})")

    # Harness-parity seeding: global seed -> dataset (np.random.choice) -> loader
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = DeNovoSampleDataset(args.num_traj)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    (out_dir / "conditions.json").write_text(json.dumps({
        "seed": args.seed,
        "num_total": args.num_traj,
        "batch_size": args.batch_size,
        "num_atoms_per_index": [int(x) for x in dataset.num_atoms],
    }, indent=2))

    model, _cfg = load_model(args.model_path)
    model.to(args.device).eval()
    T = int(model.beta_scheduler.timesteps)

    # Reseed immediately before generation (harness parity: identical noise
    # regardless of RNG consumed by model loading).
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_done = 0
    total_bytes = 0
    t0 = time.time()
    for bi, batch in enumerate(loader):
        batch = batch.to(args.device)
        # timestep choice on a separate stream: torch RNG stays harness-pure
        ts_rng = random.Random(f"{args.seed}:{bi}")
        record_ts = sorted(ts_rng.sample(range(1, T + 1), args.k_timesteps))

        final, records = sample_with_trajectory(
            model, batch, step_lr=args.step_lr, record_ts=record_ts)

        bs = int(batch.num_atoms.shape[0])
        shard = {
            "batch_index": bi,
            "traj_indices": list(range(n_done, n_done + bs)),
            "num_atoms": batch.num_atoms.detach().cpu(),
            "final": {k: v.detach().cpu() for k, v in final.items()},
            "records": records,
            "record_ts": record_ts,
        }
        shard_path = out_dir / f"shard_{bi:04d}.pt"
        torch.save(shard, shard_path)
        total_bytes += shard_path.stat().st_size
        n_done += bs
        print(f"[doob.record] shard {bi:04d}: {bs} traj, {len(records)} states, "
              f"{shard_path.stat().st_size / 1e6:.1f} MB "
              f"({n_done}/{args.num_traj}, {time.time() - t0:.0f}s)")

    manifest = {
        **{k: v for k, v in vars(args).items()},
        "model_path_resolved": str(Path(args.model_path).resolve()),
        "timesteps_T": T,
        "git_sha": _git_sha(),
        "torch": torch.__version__,
        "deterministic_algorithms": True,
        "cublas_workspace_config": cfg,
        "n_shards": (n_done + args.batch_size - 1) // args.batch_size,
        "total_bytes": total_bytes,
        "wall_sec": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[doob.record] done: {n_done} trajectories, "
          f"{total_bytes / 1e9:.2f} GB, {manifest['wall_sec']}s "
          f"-> {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
