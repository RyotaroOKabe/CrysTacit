#!/usr/bin/env python3
"""G-0: score CIF directories with the dsv9 preference potential f-hat + descriptors.

Why this exists: the 2026-08-15 HB3-FILT 12k batch shipped ELBO-family columns
(`err_*_policy`, `imp_*`) defined against a DPO policy vs its SFT reference.
H-DDO does NOT fine-tune the diffusion model -- the policy is the base model
plus guidance -- so those columns carry no comparable meaning here. The natural
per-structure quantity for a guidance arm is the preference potential itself:
f-hat(x) is exactly what the twisted sampler optimised, which makes it the right
colour for a UMAP of this batch.

⚠️⚠️ SIGN. **LOWER f-hat = the PREFERRED (flatter-band) side.** The potential is
trained only through pair margins d = f(loser) - f(winner) with the loss
-log sigmoid(d) (`dpo.potential.train`: `F.softplus(-d)`, or its Holder variant
on sigmoid(d)) -- i.e. training MAXIMISES d, pushing the winner's f DOWN. f
behaves like a cost, not a score. Measured on this checkpoint's own training
pairs: f(winner) < f(loser) on 98.5% of them (`--check_orientation`).
⚠️ This is the opposite of the naive reading, so any README, ranking or "top
candidate" selection built on f-hat MUST sort ASCENDING. The check below is a
hard assert precisely so a future run cannot ship the inverted claim.

⚠️ SCALE. f is identified only up to an additive constant, so its absolute value
means nothing -- only the ORDER within a consistently-scored set is
interpretable. This script therefore scores every arm in one pass with one
checkpoint, and the README must never quote an absolute f value.

Descriptors are computed from the same pymatgen parse, so one CIF read yields
every column: n_atoms, volume, vol_per_atom, spacegroup, crystal_family,
reduced formula, and `unscorable_elem` (any element HamGNN could not score in
the 2026-08 shares -- see UNSCORABLE below).

Run:
    PYTHONNOUSERSITE=1 PYTHONPATH=src python \
      scripts/score_cifs_fhat.py \
      --arms HDDO-dsv9:<cif_dir> G0:<cif_dir> \
      --potential_ckpt checkpoints/hl_f_dsv9/potential_final.pt \
      --model_path hydra_outputs/singlerun/2026-03-19/denovo_baseline \
      --out results/2026-09-01_hddo_screen/scores_seed2001.csv
Add --check_orientation <pairs.pt> for the G-0 smoke (asserts the sign convention
and reports pair accuracy), and --repeat 2 to measure run-to-run determinism.
"""

from __future__ import annotations

import argparse
import csv
import glob
import logging
import os
import warnings
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Elements HamGNN could not score in the 2026-08 deliveries (UNSUPPORTED_ELEM /
# MISSING_PAO_VPS across the hb4 08-15, flatband 08-25 and labelset 08-31 shares).
UNSCORABLE = {"Ac", "Am", "At", "Bk", "Cm", "Er", "Es", "Eu", "Fm", "Fr", "Gd",
              "Np", "Pa", "Pm", "Pr", "Pu", "Ra", "Tb", "Th", "Tm", "U", "Yb"}
VPA_FLAG = 100.0  # the volume-flag threshold used by every scoring share

_FAMILY_BY_SG = ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"),
                 (142, "tetragonal"), (194, "hexagonal"), (230, "cubic"))


def crystal_family(sg: int) -> str:
    for upper, fam in _FAMILY_BY_SG:
        if sg <= upper:
            return fam
    return ""


def describe(cif: Path) -> dict:
    """pymatgen descriptors from one CIF read."""
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    s = Structure.from_file(str(cif))
    els = {str(e) for e in s.composition.elements}
    sg_sym, sg_num = "", 0
    for symprec in (0.01, 0.1):
        try:
            sga = SpacegroupAnalyzer(s, symprec=symprec)
            sg_sym, sg_num = sga.get_space_group_symbol(), sga.get_space_group_number()
            break
        except Exception:  # noqa: BLE001 -- symmetry finding is best-effort
            continue
    return {
        "formula": s.composition.reduced_formula,
        "n_atoms": len(s), "volume": round(s.volume, 3),
        "vol_per_atom": round(s.volume / len(s), 3),
        "vol_flag": s.volume / len(s) > VPA_FLAG,
        "spacegroup": sg_sym, "crystal_family": crystal_family(sg_num),
        "unscorable_elem": bool(els & UNSCORABLE),
        "unscorable_which": " ".join(sorted(els & UNSCORABLE)),
        "_struct": s,
    }


def to_batch(structs, device):
    """pymatgen Structures -> the PyG-style batch CrystalPotential.forward wants."""
    from torch_geometric.data import Batch, Data

    ds = []
    for s in structs:
        a, b, c = s.lattice.abc
        al, be, ga = s.lattice.angles
        ds.append(Data(
            frac_coords=torch.tensor(s.frac_coords, dtype=torch.float),
            atom_types=torch.tensor([site.specie.Z for site in s], dtype=torch.long),
            lengths=torch.tensor([[a, b, c]], dtype=torch.float),
            angles=torch.tensor([[al, be, ga]], dtype=torch.float),
            num_atoms=torch.tensor([len(s)], dtype=torch.long),
            num_nodes=len(s),
        ))
    return Batch.from_data_list(ds).to(device)


def score_structures(model, structs, device, batch_size=64) -> list[float]:
    out: list[float] = []
    with torch.no_grad():
        for i in range(0, len(structs), batch_size):
            batch = to_batch(structs[i:i + batch_size], device)
            f = model(batch).detach().cpu().flatten()
            out.extend(float(x) for x in f)
    return out


def check_orientation(model, pairs_pt: Path, device: str, n: int = 200) -> None:
    """Assert the sign convention on the potential's OWN training pairs.

    dpo.potential.train minimises -log sigmoid(f(loser) - f(winner)), i.e. it
    maximises f(loser) - f(winner): the PREFERRED side ends up with the LOWER f.
    A hard assert, not a warning -- getting this backwards would invert every
    "top candidate" list built from the shipped column.
    """
    from torch.utils.data import DataLoader, Subset

    from dpo.preference.dataset import PreferencePairDataset, collate_preference_pairs

    # PreferencePairDataset takes the PATH (it torch.loads internally); subset
    # the Dataset, not the raw list, so the collate contract is unchanged.
    full = PreferencePairDataset(str(pairs_pt))
    ds = Subset(full, range(min(n, len(full))))
    dl = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_preference_pairs)
    # collate_preference_pairs returns a (winner_batch, loser_batch) TUPLE, and
    # model.pair_margins gives the trained logit d = f(loser) - f(winner).
    win = tot = 0
    with torch.no_grad():
        for winner_batch, loser_batch in dl:
            d = model.pair_margins(winner_batch.to(device), loser_batch.to(device)).flatten()
            win += int((d > 0).sum())   # d = f(loser) - f(winner) > 0 <=> winner has LOWER f
            tot += int(d.numel())
            if tot >= n:
                break
    acc = win / tot if tot else float("nan")
    logger.info("orientation check: f(winner) < f(loser) on %d/%d training pairs "
                "(%.3f) -- LOWER f = preferred", win, tot, acc)
    assert acc > 0.5, (
        f"sign convention violated: the winner has the lower f only {acc:.3f} of "
        "the time. Do NOT ship an f_hat ranking until this is resolved.")


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", nargs="+", required=True, help="LABEL:cif_dir")
    ap.add_argument("--potential_ckpt", default="checkpoints/hl_f_dsv9/potential_final.pt")
    ap.add_argument("--model_path", default="hydra_outputs/singlerun/2026-03-19/denovo_baseline")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed_label", default="", help="value for the `seed` column")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--check_orientation", default=None,
                    help="pairs .pt: assert higher f = preferred side (G-0 smoke)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="score twice and report max |df| (determinism smoke)")
    ap.add_argument("--limit", type=int, default=None, help="first N CIFs per arm (smoke)")
    args = ap.parse_args()

    from dpo.potential.model import load_potential

    torch.manual_seed(42)
    model, ckpt = load_potential(args.potential_ckpt, args.model_path, device=args.device)
    logger.info("potential loaded: %s (t_fixed=%s) on %s",
                args.potential_ckpt, ckpt.get("t_fixed", 1), args.device)
    if args.check_orientation:
        check_orientation(model, Path(args.check_orientation), args.device)

    rows: list[dict] = []
    for spec in args.arms:
        label, _, cif_dir = spec.partition(":")
        cifs = sorted(glob.glob(os.path.join(cif_dir, "*.cif")))
        if args.limit:
            cifs = cifs[:args.limit]
        if not cifs:
            raise SystemExit(f"no CIFs under {cif_dir}")
        logger.info("%s: %d CIFs", label, len(cifs))
        metas = [describe(Path(p)) for p in cifs]
        structs = [m.pop("_struct") for m in metas]
        f = score_structures(model, structs, args.device, args.batch_size)
        if args.repeat > 1:
            f2 = score_structures(model, structs, args.device, args.batch_size)
            drift = max(abs(a - b) for a, b in zip(f, f2))
            logger.info("determinism: max |df| over %d structures = %.3e", len(f), drift)
        for p, m, val in zip(cifs, metas, f):
            rows.append({"arm": label, "index": os.path.basename(p)[:-4],
                         "seed": args.seed_label, "cif": p, "f_hat": round(val, 6), **m})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["arm", "seed", "index", "formula", "n_atoms", "volume", "vol_per_atom",
            "vol_flag", "spacegroup", "crystal_family", "unscorable_elem",
            "unscorable_which", "f_hat", "cif"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    finite = sum(1 for r in rows if abs(r["f_hat"]) < 1e30)
    uns = sum(1 for r in rows if r["unscorable_elem"])
    logger.info("wrote %s: %d rows, f_hat finite %d, unscorable_elem %d (%.1f%%), "
                "vol_flag %d", out, len(rows), finite, uns, 100 * uns / len(rows),
                sum(1 for r in rows if r["vol_flag"]))
    return 0 if finite == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
