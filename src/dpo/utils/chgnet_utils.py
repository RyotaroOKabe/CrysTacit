"""Shared CHGNet utilities: timeout handling and property scoring."""
import logging
import signal
from typing import TypedDict

import numpy as np

logger = logging.getLogger(__name__)

# Per-structure CHGNet timeout (seconds)
DEFAULT_TIMEOUT = 60


class CHGNetTimeout(Exception):
    """Raised when a CHGNet prediction exceeds the time limit."""
    pass


class ChgnetScore(TypedDict, total=False):
    """Standard CHGNet property record (P1-B canonical scoring contract).

    ``valid`` is always present. When ``valid`` is True, all property fields are
    populated; when False, only ``valid`` and ``error`` are set. Consumers should
    gate on ``score["valid"]`` (e.g. ``score.get("valid", False)``) before reading
    property fields — this matches how ``pairing_strategies.build_pairs`` consumes
    scores.

    Fields (valid case):
        valid:               True.
        energy:              Total CHGNet energy (eV).
        energy_per_atom:     Total energy / num_atoms (eV/atom).
        total_magmom:        Sum of |per-atom magnetic moments| (μ_B).
        avg_magmom_per_atom: total_magmom / num_atoms (μ_B/atom).
        magmoms:             Per-atom magnetic moments (list[float]).
        num_atoms:           Number of atoms in the structure.
        composition:         Reduced-formula string.

    Fields (invalid case):
        valid: False.
        error: Human-readable failure reason.
    """

    valid: bool
    energy: float
    energy_per_atom: float
    total_magmom: float
    avg_magmom_per_atom: float
    magmoms: list[float]
    num_atoms: int
    composition: str
    error: str


def _timeout_handler(signum, frame):
    raise CHGNetTimeout("CHGNet prediction timed out")


def chgnet_predict_with_timeout(chgnet_model, structure, timeout=DEFAULT_TIMEOUT):
    """Run CHGNet prediction with SIGALRM timeout.

    Args:
        chgnet_model: Loaded CHGNet model.
        structure: pymatgen Structure.
        timeout: Seconds before raising CHGNetTimeout.

    Returns:
        Prediction dict from CHGNet.

    Raises:
        CHGNetTimeout: If prediction exceeds timeout.
    """
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout)
    try:
        return chgnet_model.predict_structure(structure)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def score_structure_with_chgnet(
    chgnet_model, structure, timeout: int = DEFAULT_TIMEOUT
) -> ChgnetScore:
    """Score one structure with CHGNet into the standard property contract.

    This is the canonical scorer every preference-pair builder needs (distilled
    from ``scripts/phase2/score_with_chgnet.py::score_structure``; that active
    script is unchanged — re-pointing it is approval-gated). The model is passed
    in (not loaded internally) so callers control loading/caching.

    Args:
        chgnet_model: A loaded CHGNet model exposing ``predict_structure``.
        structure: A pymatgen ``Structure`` (must support ``len()`` and
            ``.composition.reduced_formula``).
        timeout: Per-structure timeout in seconds (default
            :data:`DEFAULT_TIMEOUT`).

    Returns:
        A :class:`ChgnetScore`. On timeout or any prediction error, returns
        ``{"valid": False, "error": <reason>}`` rather than raising.
    """
    n_atoms = len(structure)
    try:
        pred = chgnet_predict_with_timeout(chgnet_model, structure, timeout)

        magmoms = pred.get("m", None)
        if magmoms is not None:
            magmoms = np.asarray(magmoms)
            total_magmom = float(np.sum(np.abs(magmoms)))
            magmoms_list = magmoms.tolist()
        else:
            total_magmom = 0.0
            magmoms_list = [0.0] * n_atoms

        energy = float(pred["e"])
        return ChgnetScore(
            valid=True,
            energy=energy,
            energy_per_atom=energy / n_atoms,
            total_magmom=total_magmom,
            avg_magmom_per_atom=total_magmom / n_atoms,
            magmoms=magmoms_list,
            num_atoms=n_atoms,
            composition=str(structure.composition.reduced_formula),
        )
    except CHGNetTimeout:
        return ChgnetScore(valid=False, error=f"CHGNet timeout (>{timeout}s)")
    except Exception as exc:  # noqa: BLE001 — record any scoring failure, never raise
        return ChgnetScore(valid=False, error=str(exc))
