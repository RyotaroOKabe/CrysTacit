"""A-4/A-5 CLI: paired de novo generation -- reference arm vs Doob-guided arm.

Mirrors the deployed harness (gen_paired_unconstrained.py) conventions so the
arms are index-paired: one shared DeNovoSampleDataset (num_atoms per index),
each arm reseeded identically before its pass => identical initial and
per-step noise; the guidance term consumes no RNG. With --hnet NONE the arm
is the plain reference process (bit-identical to the harness G0 for the same
seed/batch_size under the determinism contract).

Conventions enforced here (locked §4/§6): cuBLASLt backend, determinism
flags (CUBLAS_WORKSPACE_CONFIG must be exported before python), batch_size 50
/ step_lr 5e-6 defaults, conditions.json written before generation.

Usage:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1 PYTHONPATH=src python \
        -m dpo.doob.generate_guided \
        --arms "G0:NONE DOOB:checkpoints/hddo_hnet_v1/hnet_final.pt" \
        --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
        --num_total 200 --seed 42 \
        --out_root results/2026-08-16_doob_gen_v1
Output per arm: <out_root>/<label>/{0000.cif..., manifest.json};
shared conditions.json + guidance_stats.json at the root.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
if torch.cuda.is_available():
    torch.backends.cuda.preferred_blas_library("cublaslt")

from torch_geometric.data import DataLoader  # noqa: E402

from dpo.doob.guided_sampler import sample_guided  # noqa: E402
from dpo.doob.model import load_hnet  # noqa: E402
from dpo.generation.generate_structures import (  # noqa: E402
    DeNovoSampleDataset,
    lattices_to_params_shape,
    load_model,
)
from dpo.utils.structure_utils import batched_tensors_to_pymatgen, is_scorable  # noqa: E402


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def _failure_reason(latt_i, frac_i, types_i) -> str:
    """Classify why a structure failed validity, from raw tensors."""
    from pymatgen.core import Lattice, Structure

    if not torch.isfinite(latt_i).all() or not torch.isfinite(frac_i).all():
        return "nonfinite"
    vol = float(torch.det(latt_i).abs())
    if vol < 0.1:
        return "volume_collapse"
    if vol > 1e6:
        return "volume_explosion"
    try:
        s = Structure(Lattice(latt_i.numpy()), [int(z) for z in types_i],
                      frac_i.numpy())
        d = s.distance_matrix
        d = d + np.eye(len(s)) * 1e9
        if d.min() < 0.5:
            return "atom_overlap"
    except Exception:
        return "construction_failed"
    return "other"


def _run_arm(label, hnet, model, loader, num_total, seed, step_lr, out_root,
             collect_stats, channels="xlt", policy_ckpt=None):
    out_dir = out_root / label
    out_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device

    # reseed immediately before generation: identical noise across arms
    torch.manual_seed(seed)
    np.random.seed(seed)

    frac, types, latt, natoms = [], [], [], []
    arm_stats = []
    twisted_k = int(channels[len("twisted"):]) if channels.startswith("twisted") else None
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            if twisted_k is not None:
                from dpo.doob.twisted_sampler import sample_twisted
                final, st = sample_twisted(model, b, hnet=hnet,
                                           step_lr=step_lr,
                                           n_candidates=twisted_k,
                                           collect_stats=collect_stats)
            else:
                final, st = sample_guided(model, b, hnet=hnet, step_lr=step_lr,
                                          collect_stats=collect_stats,
                                          channels=channels)
            frac.append(final["frac_coords"].cpu())
            types.append(final["atom_types"].cpu())
            latt.append(final["lattices"].cpu())
            natoms.append(final["num_atoms"].cpu())
            if st:
                arm_stats.append(st)
    frac = torch.cat(frac); types = torch.cat(types)
    latt = torch.cat(latt); natoms = torch.cat(natoms)
    torch.save({"frac_coords": frac, "atom_types": types, "lattices": latt,
                "num_atoms": natoms}, out_dir / "raw_final.pt")
    lengths, angles = lattices_to_params_shape(latt)
    types_idx = types.argmax(dim=-1) + 1

    structs = batched_tensors_to_pymatgen(frac, types_idx, lengths, angles, natoms)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long),
                         natoms.cumsum(0)])
    per_index, valid, reasons = [], [], {}
    for i, s in enumerate(structs):
        row = {"index": i, "valid": False, "num_atoms": None, "cif": None}
        if s is not None and is_scorable(s):
            name = f"{i:04d}.cif"
            try:
                s.to(fmt="cif", filename=str(out_dir / name))
                row = {"index": i, "valid": True, "num_atoms": len(s), "cif": name}
                valid.append(i)
            except Exception:
                pass
        if not row["valid"]:
            a, b_ = int(offsets[i]), int(offsets[i + 1])
            r = _failure_reason(latt[i], frac[a:b_], types_idx[a:b_])
            row["reason"] = r
            reasons[r] = reasons.get(r, 0) + 1
        per_index.append(row)

    (out_dir / "manifest.json").write_text(json.dumps({
        "label": label, "channels": channels, "num_total": num_total,
        "policy_ckpt": policy_ckpt,
        "num_valid": len(valid), "valid_indices": valid, "seed": seed,
        "failure_reasons": reasons, "per_index": per_index,
    }, indent=2))
    print(f"[doob.gen] {label} (ch={channels}): valid {len(valid)}/{num_total} "
          f"failures {reasons}")
    return arm_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", required=True,
                    help='space-separated "LABEL:hnet_ckpt_or_NONE'
                         '[:channels[:policy_ckpt_or_NONE]]". The 4th field swaps in a'
                         ' DPO-finetuned denoiser (ladder rungs R1/R2), applied on top of'
                         ' --model_path exactly as generate_structures --dpo_checkpoint'
                         ' does. Loading weights consumes no RNG, so arms stay'
                         ' noise-paired with the untouched reference arm.')
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--num_total", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--step_lr", type=float, default=5e-6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--collect_stats", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[doob.gen] out_root: {out_root.resolve()}  (git {_git_sha()})")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = DeNovoSampleDataset(args.num_total)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    (out_root / "conditions.json").write_text(json.dumps({
        "seed": args.seed, "num_total": args.num_total,
        "batch_size": args.batch_size, "step_lr": args.step_lr,
        "num_atoms_per_index": [int(x) for x in dataset.num_atoms],
        "git_sha": _git_sha(), "torch": torch.__version__,
    }, indent=2))

    model, _ = load_model(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    all_stats = {}
    for spec in args.arms.split():
        parts = spec.split(":")
        label, ckpt = parts[0], parts[1]
        channels = parts[2] if len(parts) > 2 else "xlt"
        policy = parts[3] if len(parts) > 3 and parts[3] != "NONE" else None
        hnet = None
        if ckpt != "NONE":
            hnet, _ = load_hnet(ckpt, args.model_path, device=str(device))
        # Always restore the baseline weights first: an earlier arm may have
        # swapped in a finetuned denoiser, and arms must not leak into each other.
        model.load_state_dict(base_state)
        if policy is not None:
            pck = torch.load(policy, map_location="cpu", weights_only=False)
            model.load_state_dict(pck["state_dict"], strict=False)
            print(f"[doob.gen] {label}: policy <- {policy} "
                  f"(epoch={pck.get('epoch', '?')})")
        model.to(device).eval()
        st = _run_arm(label, hnet, model, loader, args.num_total, args.seed,
                      args.step_lr, out_root, args.collect_stats,
                      channels=channels, policy_ckpt=policy)
        if st:
            all_stats[label] = st
        del hnet
    if all_stats:
        (out_root / "guidance_stats.json").write_text(
            json.dumps(all_stats, indent=2))
    print("[doob.gen] done")


if __name__ == "__main__":
    main()
