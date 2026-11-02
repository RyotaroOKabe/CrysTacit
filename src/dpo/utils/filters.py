"""Hard structure filters for generated crystals (P1-A).

Distilled from two identical-logic source scripts (both dated, left frozen):
  - ``scripts/filter_structures.py`` (crystal dicts)
  - ``scripts/filter_cifs.py`` (pymatgen Structures)

Canonical input is a pymatgen ``Structure``; :func:`filter_crystal` is a thin shim for
crystal dicts (via ``crystal_dict_to_structure``). Each filter returns
``(passed: bool, reason: str)`` — ``reason`` is ``"ok"`` on pass, or a short failure label
on fail. This is richer than ``constraint_checker.py`` (bare-bool returns) and adds the
complexity / radioactive / SMACT checks the relaxation pipeline relies on.

Thresholds are explicit parameters with documented defaults (no module-level magic numbers
silently shared between callers). The five filters, applied in order:
  1. Lattice sanity (lengths, angles, volume/atom)
  2. Atom count (>= ``min_atoms``)
  3. Compositional complexity (<= ``max_elements`` distinct elements)
  4. Radioactive / rare elements (max atomic number <= ``max_Z``)
  5. SMACT charge balance
"""
import logging

import numpy as np
from pymatgen.core import Structure

from dpo.utils.structure_utils import crystal_dict_to_structure

logger = logging.getLogger(__name__)

# Default lattice-sanity thresholds (Å / degrees), matching the source scripts.
MIN_LENGTH = 0.5
MAX_LENGTH = 50.0
MIN_ANGLE = 20.0
MAX_ANGLE = 160.0
MIN_VOLUME_PER_ATOM = 1.0

# Default composition limits. NOTE: the relaxation/flatband pipelines passed
# ``max_elements=4`` on the CLI; 10 here is a permissive default — set it explicitly.
DEFAULT_MAX_ELEMENTS = 10
DEFAULT_MAX_Z = 83  # exclude elements heavier than Bi (radioactive / rare)


def filter_lattice(
    structure: Structure,
    *,
    min_length: float = MIN_LENGTH,
    max_length: float = MAX_LENGTH,
    min_angle: float = MIN_ANGLE,
    max_angle: float = MAX_ANGLE,
    min_volume_per_atom: float = MIN_VOLUME_PER_ATOM,
) -> tuple[bool, str]:
    """Reject structures with degenerate lattice lengths, angles, or volume/atom."""
    lengths = np.array(structure.lattice.abc, dtype=float)
    angles = np.array(structure.lattice.angles, dtype=float)
    if np.any(lengths < min_length) or np.any(lengths > max_length):
        return False, "invalid_lattice_length"
    if np.any(angles < min_angle) or np.any(angles > max_angle):
        return False, "invalid_lattice_angle"
    if structure.lattice.volume / len(structure) < min_volume_per_atom:
        return False, "invalid_lattice_volume"
    return True, "ok"


def filter_atom_count(structure: Structure, *, min_atoms: int = 2) -> tuple[bool, str]:
    """Reject structures with fewer than ``min_atoms`` atoms."""
    if len(structure) < min_atoms:
        return False, "too_few_atoms"
    return True, "ok"


def filter_complexity(
    structure: Structure, *, max_elements: int = DEFAULT_MAX_ELEMENTS
) -> tuple[bool, str]:
    """Reject structures with more than ``max_elements`` distinct elements."""
    if len(structure.composition.elements) > max_elements:
        return False, "too_complex"
    return True, "ok"


def filter_radioactive(
    structure: Structure, *, max_Z: int = DEFAULT_MAX_Z
) -> tuple[bool, str]:
    """Reject structures containing any element heavier than ``max_Z``."""
    for element in structure.composition.elements:
        if element.Z > max_Z:
            return False, "radioactive_element"
    return True, "ok"


def filter_smact(structure: Structure) -> tuple[bool, str]:
    """Reject charge-imbalanced compositions via SMACT.

    Returns ``(False, "smact_error")`` if SMACT is unavailable or raises — faithful
    to the source behaviour (a SMACT failure is treated as a filter failure, never
    propagated).
    """
    try:
        from smact.screening import smact_validity

        if not smact_validity(structure.composition):
            return False, "charge_imbalance"
        return True, "ok"
    except Exception as exc:  # noqa: BLE001 — SMACT failure == filter failure, never raise
        logger.debug("SMACT error: %s", exc)
        return False, "smact_error"


def filter_structure(
    structure: Structure,
    *,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    max_Z: int = DEFAULT_MAX_Z,
    check_smact: bool = True,
) -> tuple[bool, str]:
    """Apply all hard filters in order; stop at the first failure.

    Args:
        structure: A pymatgen ``Structure``.
        max_elements: Max distinct elements (complexity filter).
        max_Z: Max atomic number, inclusive (radioactive filter).
        check_smact: If False, skip the SMACT charge-balance filter (useful when
            SMACT is unavailable or undesired).

    Returns:
        ``(True, "ok")`` if all filters pass, else ``(False, <failure_label>)``
        for the first filter that fails.
    """
    steps = [
        lambda s: filter_lattice(s),
        lambda s: filter_atom_count(s),
        lambda s: filter_complexity(s, max_elements=max_elements),
        lambda s: filter_radioactive(s, max_Z=max_Z),
    ]
    if check_smact:
        steps.append(lambda s: filter_smact(s))

    for step in steps:
        passed, reason = step(structure)
        if not passed:
            return False, reason
    return True, "ok"


def filter_crystal(
    crystal: dict,
    *,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    max_Z: int = DEFAULT_MAX_Z,
    check_smact: bool = True,
) -> tuple[bool, str]:
    """Thin shim: convert a crystal dict to a Structure, then :func:`filter_structure`.

    Returns ``(False, "parse_error")`` if the crystal dict cannot be converted to a
    valid pymatgen Structure.
    """
    structure = crystal_dict_to_structure(crystal)
    if structure is None:
        return False, "parse_error"
    return filter_structure(
        structure, max_elements=max_elements, max_Z=max_Z, check_smact=check_smact
    )
