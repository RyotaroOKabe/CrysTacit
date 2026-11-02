"""MLIP -> FC2 -> phonopy, on the procedure frozen for P44.

Type:   reusable module.

The point of P44 is to choose the instrument for Gate E, so every difference between the
MLIP path and the DFT path that is NOT the model itself has to be removed:

  * same input cell        -- the phonopy primitive cell that produced the P37 descriptors
  * same supercell matrix  -- read from the DFT record, never re-derived
  * same displacement      -- 0.01 A, phonopy default
  * NAC OFF on both sides  -- an MLIP has no Born charges, so leaving
                              NAC on for DFT would make the comparison asymmetric
  * same extractor         -- descriptors_for_record() with its frozen constants

The one thing that is NOT copied from DFT is the geometry: FC2 must be evaluated at the
MODEL's own minimum, otherwise the residual forces of a foreign geometry contaminate the
second derivative. Hence the relaxation, whose settings are themselves frozen below.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ---- frozen -------------------------------------------------
DISPLACEMENT = 0.01          # Angstrom, phonopy default
FMAX = 1e-3                  # eV/Angstrom
MAX_RELAX_STEPS = 500
SYMPREC = 1e-5               # matches the same-N convention

MODELS = ("chgnet", "mace", "mattersim")
# Pinned checkpoints.
MATTERSIM_CKPT = "mattersim-v1.0.0-5M"
MACE_CKPT = "medium"


@dataclass(frozen=True)
class Params:
    displacement: float = DISPLACEMENT
    fmax: float = FMAX
    max_relax_steps: int = MAX_RELAX_STEPS
    symprec: float = SYMPREC


def make_calculator(model: str, device: str = "cuda"):
    """One ASE calculator per model name. Weights are pre-fetched (locked section 9)."""
    if model == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator
        return CHGNetCalculator(use_device=device)
    if model == "mace":
        from mace.calculators import mace_mp
        return mace_mp(model=MACE_CKPT, device=device, default_dtype="float64")
    if model == "mattersim":
        from mattersim.forcefield import MatterSimCalculator
        return MatterSimCalculator(load_path=MATTERSIM_CKPT, device=device)
    raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")


def relax(atoms, calc, p: Params = Params()) -> tuple[object, bool, int]:
    """FIRE relaxation of cell + positions with the symmetry held fixed.

    Returns (atoms, converged, nsteps). A material that does not converge is a FAILURE,
    not a warning -- it is dropped rather than taking a half-relaxed FC2.
    """
    from ase.constraints import FixSymmetry
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    atoms = atoms.copy()
    atoms.calc = calc
    atoms.set_constraint(FixSymmetry(atoms, symprec=p.symprec))
    filt = FrechetCellFilter(atoms)
    opt = FIRE(filt, logfile=None)
    opt.run(fmax=p.fmax, steps=p.max_relax_steps)
    # Convergence is recomputed from the forces rather than read off the optimizer:
    # Optimizer.converged() changed signature across ASE versions (it wants the gradient
    # in the version installed here), and this check is what fmax actually means.
    g = filt.get_forces()
    fmax_now = float(np.sqrt((g ** 2).sum(axis=1)).max())
    atoms.set_constraint()
    return atoms, bool(fmax_now < p.fmax), int(opt.get_number_of_steps())


def fc2_phonopy(atoms, supercell_matrix, calc, p: Params = Params(),
                enforce_asr: bool = False):
    """Finite-displacement FC2 from MLIP forces, returned as a loaded Phonopy object.

    enforce_asr defaults to False so the P44 measurement reproduces byte-for-byte. Any new
    run should pass True -- see the comment at the bottom of this function.
    """
    import phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    unit = PhonopyAtoms(symbols=atoms.get_chemical_symbols(),
                        cell=atoms.get_cell().array,
                        scaled_positions=atoms.get_scaled_positions())
    ph = phonopy.Phonopy(unit, supercell_matrix=np.asarray(supercell_matrix, dtype=int),
                         primitive_matrix=None, symprec=p.symprec, log_level=0)
    ph.generate_displacements(distance=p.displacement)

    from ase import Atoms
    forces = []
    for sc in ph.supercells_with_displacements:
        a = Atoms(symbols=sc.symbols, cell=sc.cell,
                  scaled_positions=sc.scaled_positions, pbc=True)
        a.calc = calc
        forces.append(a.get_forces())
    ph.forces = np.asarray(forces)
    ph.produce_force_constants()
    # ---- acoustic sum rule -------------------------------------------------
    # NOT enabled for the P44 run (2026-08-25). Omitting it leaves the three Gamma acoustic
    # modes at a residual +/- 1e-3 .. 1e-2 THz instead of exactly zero, which is the same
    # order as IMAG_TOL = -1e-3 THz -- so the stability flag was reading numerical noise.
    # Measured evidence: MACE's median min_freq over 387 materials was -0.0007 THz, and
    # 56% of MatterSim's cases sat in (-0.05, -0.001). The DFT records are symmetrised, so
    # this was an asymmetry between the two sides, not a property of the models.
    # Kept behind a flag so the P44 result stays reproducible exactly as it was measured.
    if enforce_asr:
        ph.symmetrize_force_constants()
    return ph
