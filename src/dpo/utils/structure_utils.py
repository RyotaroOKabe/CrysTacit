"""Shared structure conversion and validation utilities."""
import numpy as np
from pymatgen.core.structure import Structure
from pymatgen.core.lattice import Lattice

from diffcsp.common.data_utils import chemical_symbols

# Structure validation thresholds
MIN_VOLUME = 0.1
MIN_INTERATOMIC_DISTANCE = 0.5
MAX_ATOMS_FOR_SCORING = 200
MAX_VOLUME_FOR_SCORING = 1e6


_FAILURE_COUNTS = {"volume_collapse": 0, "atom_overlap": 0, "volume_explosion": 0}


def validate_structure(structure, _track=True):
    """Check if a pymatgen Structure is physically valid.

    Returns True if structure has reasonable volume and interatomic distances.
    """
    if structure.volume > MAX_VOLUME_FOR_SCORING:
        if _track:
            _FAILURE_COUNTS["volume_explosion"] += 1
        return False
    if structure.volume < MIN_VOLUME:
        if _track:
            _FAILURE_COUNTS["volume_collapse"] += 1
        return False
    dist_mat = structure.distance_matrix
    np.fill_diagonal(dist_mat, 100.0)
    if dist_mat.min() < MIN_INTERATOMIC_DISTANCE:
        if _track:
            _FAILURE_COUNTS["atom_overlap"] += 1
        return False
    return True


def get_failure_counts():
    """Return the current failure mode counters without resetting."""
    return dict(_FAILURE_COUNTS)


def reset_failure_counts():
    """Reset all failure mode counters to zero."""
    _FAILURE_COUNTS["volume_collapse"] = 0
    _FAILURE_COUNTS["atom_overlap"] = 0
    _FAILURE_COUNTS["volume_explosion"] = 0


def is_scorable(structure):
    """Check if a structure can be safely scored with CHGNet.

    Filters out pathological structures that could OOM or hang.
    """
    return (structure is not None
            and len(structure) <= MAX_ATOMS_FOR_SCORING
            and structure.volume <= MAX_VOLUME_FOR_SCORING)


def crystal_dict_to_structure(crystal):
    """Convert a crystal dict to pymatgen Structure.

    Args:
        crystal: Dict with 'frac_coords', 'atom_types', 'lengths', 'angles'.

    Returns:
        pymatgen Structure or None if invalid.
    """
    try:
        species = [chemical_symbols[t] for t in crystal['atom_types']]
        lattice = Lattice.from_parameters(
            *crystal['lengths'].tolist(),
            *crystal['angles'].tolist(),
        )
        structure = Structure(
            lattice=lattice,
            species=species,
            coords=crystal['frac_coords'],
            coords_are_cartesian=False,
        )
        return structure if validate_structure(structure) else None
    except Exception:
        return None


def structure_to_crystal(structure: Structure) -> dict:
    """Convert a pymatgen Structure to the project crystal dict format.

    Inverse of crystal_dict_to_structure. atom_types uses atomic numbers
    (1-indexed, matching diffcsp.common.data_utils.chemical_symbols).
    """
    return {
        "frac_coords": np.array(structure.frac_coords, dtype=np.float32),
        "atom_types":  np.array([site.specie.Z for site in structure], dtype=np.int64),
        "lengths":     np.array(structure.lattice.abc, dtype=np.float32),
        "angles":      np.array(structure.lattice.angles, dtype=np.float32),
        "num_atoms":   len(structure),
    }


def batched_tensors_to_crystal_dicts(frac_coords, atom_types, lengths, angles, num_atoms):
    """Convert batched tensors to list of crystal dicts.

    Args:
        frac_coords: (N_total, 3) tensor of fractional coordinates.
        atom_types: (N_total,) tensor of atom type indices.
        lengths: (B, 3) tensor of lattice lengths.
        angles: (B, 3) tensor of lattice angles.
        num_atoms: (B,) tensor of atom counts.

    Returns:
        List of crystal dicts.
    """
    start_idx = 0
    crystal_list = []
    for batch_idx, num_atom in enumerate(num_atoms.tolist()):
        crystal_list.append({
            'frac_coords': frac_coords[start_idx:start_idx + num_atom].numpy(),
            'atom_types': atom_types[start_idx:start_idx + num_atom].numpy(),
            'lengths': lengths[batch_idx].numpy(),
            'angles': angles[batch_idx].numpy(),
            'num_atoms': num_atom,
        })
        start_idx += num_atom
    return crystal_list


def batched_tensors_to_pymatgen(frac_coords, atom_types, lengths, angles, num_atoms):
    """Convert batched tensors to list of pymatgen Structures.

    Args:
        frac_coords: (N_total, 3) tensor of fractional coordinates.
        atom_types: (N_total,) tensor of atom type indices (1-indexed).
        lengths: (B, 3) tensor of lattice lengths in Angstrom.
        angles: (B, 3) tensor of lattice angles in degrees.
        num_atoms: (B,) tensor of atom counts per structure.

    Returns:
        List of pymatgen Structures (None for invalid entries).
    """
    structures = []
    start_idx = 0
    for i, n in enumerate(num_atoms.tolist()):
        try:
            species = [chemical_symbols[t] for t in atom_types[start_idx:start_idx + n].tolist()]
            lattice = Lattice.from_parameters(
                *lengths[i].tolist(), *angles[i].tolist(),
            )
            struct = Structure(
                lattice=lattice,
                species=species,
                coords=frac_coords[start_idx:start_idx + n].numpy(),
                coords_are_cartesian=False,
            )
            structures.append(struct if validate_structure(struct) else None)
        except Exception:
            structures.append(None)
        start_idx += n
    return structures
