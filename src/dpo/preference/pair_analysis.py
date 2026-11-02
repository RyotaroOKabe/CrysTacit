"""Per-pair diagnostic features for a preference-pair dataset (P1-C).

Distilled from ``scripts/analyze_a_vs_b_gap.py``
(dated, left frozen). That script mixed feature extraction with plotting and carried
defensive branches for two inconsistent pair schemas; here we keep **only** the computation
and enforce the canonical :class:`~dpo.preference.pairing_strategies.PreferencePair` schema
(``winner_score`` / ``loser_score`` are dicts, ``winner_crystal`` / ``loser_crystal`` are
crystal dicts, ``margin`` is a float). Plotting stays in the dated script.

This is the diagnostic tool for the reward–property misalignment investigation: it surfaces
per-pair margin, size, energy asymmetry, compositional overlap, and lattice similarity.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)

#: Feature arrays returned by :func:`extract_pair_features` (all float, shape ``(N_pairs,)``).
FEATURE_KEYS = (
    "margin",
    "n_atoms",
    "winner_energy",
    "loser_energy",
    "comp_iou",
    "lattice_reldist",
    "winner_n_unique",
    "loser_n_unique",
)


def _to_1d_float(x) -> np.ndarray:
    """Convert a tensor / list / ndarray to a 1-D float numpy array (no torch import)."""
    if hasattr(x, "detach"):  # torch.Tensor, without importing torch
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float).ravel()


def _atom_type_set(crystal: dict) -> set[int]:
    """Distinct (1-indexed) atomic numbers present in a crystal dict."""
    return {int(a) for a in _to_1d_float(crystal["atom_types"])}


def extract_pair_features(
    pairs: list[dict], *, energy_key: str = "energy_per_atom"
) -> dict[str, np.ndarray]:
    """Compute diagnostic features for a canonical preference-pair dataset.

    Each pair must follow the canonical ``PreferencePair`` schema (as produced by
    ``pairing_strategies.build_pairs``): ``margin`` (float), ``winner_crystal`` /
    ``loser_crystal`` (crystal dicts with ``atom_types`` and ``lengths``), and
    ``winner_score`` / ``loser_score`` (dicts carrying ``energy_key``). Missing keys
    raise ``KeyError`` — schema enforcement is intentional (no defensive fallbacks).

    Args:
        pairs: List of canonical ``PreferencePair`` dicts.
        energy_key: Score-dict key for the per-atom energy used as the energy feature
            (default ``"energy_per_atom"``).

    Returns:
        A dict keyed by :data:`FEATURE_KEYS`, each a float ``np.ndarray`` of shape
        ``(len(pairs),)``:
            margin           — ``pair["margin"]`` (always >= 0).
            n_atoms          — atom count of the winner crystal.
            winner_energy    — ``winner_score[energy_key]``.
            loser_energy     — ``loser_score[energy_key]``.
            comp_iou         — element-set IoU between winner and loser (NaN if both empty).
            lattice_reldist  — ``||L_w - L_l|| / ||L_w||`` (NaN if ``||L_w|| == 0``).
            winner_n_unique  — distinct element count in the winner.
            loser_n_unique   — distinct element count in the loser.
    """
    margins: list[float] = []
    n_atoms: list[float] = []
    winner_energy: list[float] = []
    loser_energy: list[float] = []
    comp_iou: list[float] = []
    lattice_reldist: list[float] = []
    winner_n_unique: list[float] = []
    loser_n_unique: list[float] = []

    for pair in pairs:
        wc = pair["winner_crystal"]
        lc = pair["loser_crystal"]

        margins.append(float(pair["margin"]))
        n_atoms.append(float(wc["num_atoms"]))
        winner_energy.append(float(pair["winner_score"][energy_key]))
        loser_energy.append(float(pair["loser_score"][energy_key]))

        w_types = _atom_type_set(wc)
        l_types = _atom_type_set(lc)
        union = w_types | l_types
        comp_iou.append(len(w_types & l_types) / len(union) if union else np.nan)
        winner_n_unique.append(float(len(w_types)))
        loser_n_unique.append(float(len(l_types)))

        w_len = _to_1d_float(wc["lengths"])
        l_len = _to_1d_float(lc["lengths"])
        norm_w = float(np.linalg.norm(w_len))
        lattice_reldist.append(
            float(np.linalg.norm(w_len - l_len) / norm_w) if norm_w > 0 else np.nan
        )

    return {
        "margin": np.array(margins, dtype=float),
        "n_atoms": np.array(n_atoms, dtype=float),
        "winner_energy": np.array(winner_energy, dtype=float),
        "loser_energy": np.array(loser_energy, dtype=float),
        "comp_iou": np.array(comp_iou, dtype=float),
        "lattice_reldist": np.array(lattice_reldist, dtype=float),
        "winner_n_unique": np.array(winner_n_unique, dtype=float),
        "loser_n_unique": np.array(loser_n_unique, dtype=float),
    }
