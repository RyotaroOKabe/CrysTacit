"""Win-rate evaluation for DPO models.

Generates structures from both baseline and DPO-finetuned models,
scores them with CHGNet, and computes the win-rate.

win_rate = (# times DPO sample has higher property value) / total_comparisons
"""
import json
import signal
import multiprocessing as mp
import numpy as np
from tqdm import tqdm
from pathlib import Path

from pymatgen.core.structure import Structure
from chgnet.model import CHGNet

from dpo.utils.chgnet_utils import (
    CHGNetTimeout, _timeout_handler, chgnet_predict_with_timeout,
    DEFAULT_TIMEOUT as CHGNET_TIMEOUT,
)
from dpo.utils.structure_utils import (
    batched_tensors_to_pymatgen, is_scorable,
)

# Elemental reference energies for formation energy computation
_ELEMENTAL_REFS = None
_ELEMENTAL_REFS_PATH = Path(__file__).resolve().parents[2] / "data" / "elemental_references" / "chgnet_refs_simple.json"


def _load_elemental_refs():
    """Load CHGNet elemental reference energies (lazy, cached)."""
    global _ELEMENTAL_REFS
    if _ELEMENTAL_REFS is None:
        if _ELEMENTAL_REFS_PATH.exists():
            with open(_ELEMENTAL_REFS_PATH) as f:
                _ELEMENTAL_REFS = json.load(f)
        else:
            print(f"WARNING: Elemental references not found at {_ELEMENTAL_REFS_PATH}")
            print("  Run: python scripts/phase2/compute_elemental_references.py")
            _ELEMENTAL_REFS = {}
    return _ELEMENTAL_REFS


def _compute_formation_energy(struct, total_energy_per_atom):
    """Compute formation energy: Ef = E_total/N - sum(x_i * E_ref_i)."""
    refs = _load_elemental_refs()
    composition = struct.composition.fractional_composition
    ref_sum = 0.0
    for elem, frac in composition.items():
        elem_str = str(elem)
        if elem_str not in refs:
            return None  # Missing reference
        ref_sum += frac * refs[elem_str]
    return total_energy_per_atom - ref_sum


# Backward compatibility alias
_CHGNetTimeout = CHGNetTimeout


def _compute_score(struct, property_name, chgnet_model, pred):
    if property_name == "magmom":
        magmoms = np.array(pred.get("m", [0]))
        return float(np.sum(np.abs(magmoms))) / len(struct)
    elif property_name == "energy":
        return -float(pred["e"]) / len(struct)
    elif property_name == "formation_energy":
        e_total = float(pred["e"])
        ef = _compute_formation_energy(struct, e_total)
        return -ef if ef is not None else None
    elif property_name == "bulk_modulus":
        return _compute_bulk_modulus_eos(struct, chgnet_model)
    else:
        return None


def _compute_bulk_modulus_eos(struct, chgnet_model):
    """Compute bulk modulus via 5-point EOS fitting with CHGNet.

    Returns K in GPa (higher = stiffer), or None on failure.
    """
    strains = [-0.02, -0.01, 0.0, 0.01, 0.02]
    v0 = struct.volume
    volumes, energies = [], []
    for strain in strains:
        deformed = struct.copy()
        deformed.scale_lattice(v0 * (1.0 + strain))
        pred = chgnet_model.predict_structure(deformed)
        e_total = float(pred["e"]) * len(deformed)
        volumes.append(deformed.volume)
        energies.append(e_total)
    volumes = np.array(volumes)
    energies = np.array(energies)
    if not np.all(np.isfinite(energies)):
        return None
    coeffs = np.polyfit(volumes, energies, 2)
    k_gpa = abs(v0 * 2 * coeffs[0]) * 160.2176634
    if k_gpa < 0.1 or k_gpa > 2000:
        return None
    return k_gpa


def _score_batch_subprocess(struct_dicts, property_name, result_queue):
    """Score a batch of structures in an isolated child process.

    Puts (index, score) tuples into result_queue.
    If this process is killed by SIGBUS, the parent detects it.
    Uses CPU-only CHGNet to avoid CUDA re-init issues after fork/spawn.
    """
    chgnet = CHGNet.load(use_device="cpu")
    for idx, sd in struct_dicts:
        try:
            struct = Structure.from_dict(sd)
            if not is_scorable(struct):
                result_queue.put((idx, None))
                continue
            pred = chgnet_predict_with_timeout(chgnet, struct, CHGNET_TIMEOUT)
            score = _compute_score(struct, property_name, chgnet, pred)
            result_queue.put((idx, score))
        except Exception:
            result_queue.put((idx, None))


def structures_to_pymatgen(frac_coords, atom_types, lengths, angles, num_atoms):
    """Convert generated structures to pymatgen Structure objects."""
    return batched_tensors_to_pymatgen(frac_coords, atom_types, lengths, angles, num_atoms)


def score_structures(structures, chgnet=None, property_name="magmom",
                     timeout=CHGNET_TIMEOUT, use_subprocess=False):
    """Score structures with CHGNet.

    Returns property values for valid structures, None for invalid.
    Includes memory safety for pathological structures and per-structure
    timeout to prevent CHGNet hangs on degenerate geometries.

    If use_subprocess=True, each structure is scored in an isolated child
    process so that SIGBUS/SIGFPE on pathological structures cannot kill
    the parent.  Slower (~10x) but crash-proof.
    """
    if use_subprocess:
        return _score_structures_subprocess(structures, property_name, timeout)

    if chgnet is None:
        chgnet = CHGNet.load()

    scores = []
    n_timeout = 0
    for struct in tqdm(structures, desc="Scoring"):
        if struct is None:
            scores.append(None)
            continue
        try:
            if not is_scorable(struct):
                scores.append(None)
                continue
            pred = chgnet_predict_with_timeout(chgnet, struct, timeout)
            if property_name not in ("magmom", "energy", "formation_energy", "bulk_modulus"):
                raise ValueError(f"Unknown property: {property_name}")
            score = _compute_score(struct, property_name, chgnet, pred)
            scores.append(score)
        except CHGNetTimeout:
            n_timeout += 1
            scores.append(None)
        except Exception:
            scores.append(None)
    if n_timeout > 0:
        print(f"  CHGNet timeout on {n_timeout} structures (>{timeout}s each)")
    return scores


def _score_structures_subprocess(structures, property_name, timeout):
    """Score structures in an isolated subprocess.

    If the child crashes (SIGBUS/SIGFPE), the parent survives and marks
    remaining structures in that batch as None, then restarts a new child
    for the rest.
    """
    # Prepare list of (index, struct_dict) for valid structures
    work = []
    scores = [None] * len(structures)
    for i, s in enumerate(structures):
        if is_scorable(s):
            work.append((i, s.as_dict()))

    print(f"  Subprocess scoring: {len(work)} valid structures "
          f"(of {len(structures)} total)")

    scored = set()
    n_crash = 0
    remaining = list(work)

    while remaining:
        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        child = ctx.Process(
            target=_score_batch_subprocess,
            args=(remaining, property_name, result_queue),
        )
        child.start()

        # Collect results until child finishes or dies
        last_idx_seen = -1
        while child.is_alive() or not result_queue.empty():
            try:
                idx, score = result_queue.get(timeout=timeout + 10)
                scores[idx] = score
                scored.add(idx)
                last_idx_seen = idx
            except Exception:
                break

        child.join(timeout=5)
        if child.exitcode is not None and child.exitcode != 0:
            n_crash += 1
            print(f"  CHGNet subprocess crashed (exit={child.exitcode}), "
                  f"scored {len(scored)}/{len(work)} so far")
        if child.is_alive():
            child.terminate()
            child.join(timeout=5)

        # Remove scored items from remaining
        remaining = [(i, sd) for i, sd in remaining if i not in scored]

        # If the child crashed and we still have work, skip the structure
        # that caused the crash (the next unscored one)
        if remaining and child.exitcode != 0:
            crash_idx = remaining[0][0]
            scores[crash_idx] = None
            scored.add(crash_idx)
            remaining = remaining[1:]

        # If child completed normally, we're done
        if child.exitcode == 0:
            break

    if n_crash > 0:
        print(f"  CHGNet subprocess crashes: {n_crash} restarts, "
              f"{len(scored)}/{len(work)} scored")
    else:
        print(f"  Scored {len(scored)}/{len(work)} structures successfully")
    return scores


def compute_win_rate(dpo_scores, baseline_scores):
    """Compute win-rate between DPO and baseline scores.

    Only counts pairs where both scores are valid (not None).

    Returns:
        win_rate: Fraction of pairs where DPO wins.
        stats: Dict with detailed statistics.
    """
    wins = 0
    ties = 0
    losses = 0
    valid_pairs = 0

    dpo_valid = []
    baseline_valid = []

    for d, b in zip(dpo_scores, baseline_scores):
        if d is not None and b is not None:
            valid_pairs += 1
            dpo_valid.append(d)
            baseline_valid.append(b)
            if d > b:
                wins += 1
            elif d == b:
                ties += 1
            else:
                losses += 1

    if valid_pairs == 0:
        return 0.0, {"error": "No valid pairs"}

    win_rate = wins / valid_pairs
    dpo_valid = np.array(dpo_valid)
    baseline_valid = np.array(baseline_valid)

    stats = {
        "win_rate": win_rate,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "valid_pairs": valid_pairs,
        "dpo_mean": float(np.mean(dpo_valid)),
        "dpo_std": float(np.std(dpo_valid)),
        "baseline_mean": float(np.mean(baseline_valid)),
        "baseline_std": float(np.std(baseline_valid)),
        "mean_improvement": float(np.mean(dpo_valid) - np.mean(baseline_valid)),
    }

    return win_rate, stats


def evaluate_structural_validity(structures):
    """Evaluate structural validity metrics.

    Returns:
        metrics: Dict with validity rates.
    """
    total = len(structures)
    valid = sum(1 for s in structures if s is not None)

    metrics = {
        "total_structures": total,
        "valid_structures": valid,
        "validity_rate": valid / total if total > 0 else 0.0,
    }

    return metrics


def evaluate_composition_diversity(structures):
    """Evaluate composition diversity for De Novo models.

    Returns:
        metrics: Dict with diversity statistics.
    """
    compositions = []
    element_counts = {}

    for struct in structures:
        if struct is None:
            continue
        comp = struct.composition.reduced_formula
        compositions.append(comp)
        for el in struct.composition.elements:
            el_str = str(el)
            element_counts[el_str] = element_counts.get(el_str, 0) + 1

    unique_comps = len(set(compositions))
    total_comps = len(compositions)

    # Magnetic element fraction
    magnetic_elements = {"Fe", "Co", "Ni", "Mn", "Cr", "V", "Gd", "Nd", "Sm"}
    total_el_count = sum(element_counts.values())
    magnetic_count = sum(
        element_counts.get(el, 0) for el in magnetic_elements
    )

    metrics = {
        "total_compositions": total_comps,
        "unique_compositions": unique_comps,
        "composition_diversity": unique_comps / total_comps if total_comps > 0 else 0,
        "magnetic_element_fraction": magnetic_count / total_el_count if total_el_count > 0 else 0,
        "top_elements": dict(sorted(element_counts.items(), key=lambda x: -x[1])[:10]),
    }

    return metrics
