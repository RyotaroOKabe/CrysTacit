"""K0: collect the training-corpus
materials from the omega_ac_max fold files, write one CIF per material (for the f-hat scorer,
K1), and join them to the true kappa_L / descriptor table.

One-time script. CPU, minutes.

Output:
  results/2026-09-11_phonon_kappa_posthoc/corpus.csv        one row per material
  results/2026-09-11_phonon_kappa_posthoc/corpus_cifs/<mp_id>.cif
  results/2026-09-11_phonon_kappa_posthoc/k0_summary.json

    PYTHONNOUSERSITE=1 python scripts/k0_join_corpus.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Lattice, Structure

ROOT = Path(__file__).resolve().parents[2]
FOLDS = ROOT / "data/preference_pairs/phonon_n20_2026-08/folds"
DESC = ROOT / "results/2026-08-25_phonon_preference/descriptors.parquet"
OUT = ROOT / "results/2026-09-11_phonon_kappa_posthoc"


def crystal_to_structure(c):
    lat = Lattice.from_parameters(*[float(x) for x in c["lengths"]], *[float(x) for x in c["angles"]])
    return Structure(lat, [int(z) for z in c["atom_types"]], np.asarray(c["frac_coords"], dtype=float))


def main():
    global FOLDS, DESC, OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", type=Path, default=FOLDS)
    ap.add_argument("--desc", type=Path, default=DESC)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    FOLDS = a.folds
    DESC = a.desc
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    cif_dir = OUT / "corpus_cifs"
    cif_dir.mkdir(exist_ok=True)
    mats = {}
    for k in range(5):
        d = torch.load(FOLDS / f"fold{k}_phonon_omega_ac_max.pt", weights_only=False, map_location="cpu")
        for p in d["pairs"]:
            for side in ("w", "l"):
                mp = p[f"mp_id_{side}"]
                if mp in mats:
                    assert mats[mp]["fold"] == k, f"{mp} appears in two folds"
                    continue
                c = p["winner_crystal" if side == "w" else "loser_crystal"]
                s = crystal_to_structure(c)
                sc = p["winner_score" if side == "w" else "loser_score"]["omega_ac_max"]
                mats[mp] = dict(mp_id=mp, fold=k, n=int(c["num_atoms"]), vpa=float(s.volume / len(s)),
                                mean_mass=float(np.mean([sp.atomic_mass for sp in s.species])),
                                density=float(s.density), omega_ac_max_pairs=float(sc),
                                formula=s.composition.reduced_formula)
                s.to(filename=str(cif_dir / f"{mp}.cif"))
    df = pd.DataFrame(list(mats.values()))
    desc = pd.read_parquet(DESC)
    desc = desc.rename(columns={"klat[W/mK]": "klat"})[["mp_id", "klat", "omega_ac_max", "omega_max", "omega_opt_min",
                                                        "v_rms", "R_AO", "F_low_opt", "S_LF_flat", "natoms_prim", "spg_number"]]
    m = df.merge(desc, on="mp_id", how="left")
    m["has_klat"] = m["klat"].notna() & (m["klat"] > 0)
    m["log10_klat"] = np.where(m["has_klat"], np.log10(m["klat"].where(m["has_klat"], 1.0)), np.nan)
    # sanity: the omega used to build the pairs must equal the descriptor table's omega
    dev = (m["omega_ac_max_pairs"] - m["omega_ac_max"]).abs()
    m.to_csv(OUT / "corpus.csv", index=False)
    summ = dict(n_materials=int(len(m)), n_with_klat=int(m["has_klat"].sum()),
                per_fold=m.groupby("fold")["has_klat"].agg(["size", "sum"]).astype(int).to_dict(),
                omega_pairs_vs_table_max_abs_dev=float(np.nanmax(dev)),
                klat_log10_range=[float(np.nanmin(m["log10_klat"])), float(np.nanmax(m["log10_klat"]))],
                n_cif=len(list(cif_dir.glob("*.cif"))))
    (OUT / "k0_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
