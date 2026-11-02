"""Structure relaxation utilities.

Provides an MLIP-agnostic relax_structures() function that accepts any
ASE-compatible relaxer with a .relax() method. Defaults to CHGNet
StructOptimizer when no relaxer is provided.

Supports per-structure SIGALRM timeout to prevent hangs on pathological
structures (inherited from scripts/2026-05-21_structure_relaxation_pipeline).
"""
import signal


class _Timeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _Timeout()


def relax_structures(
    structures: list,
    relaxer=None,
    fmax: float = 0.1,
    steps: int = 100,
    timeout_s: int = 30,
) -> list:
    """Relax a list of pymatgen Structures with any ASE-compatible relaxer.

    Args:
        structures: List of pymatgen Structure objects (None entries allowed).
        relaxer: ASE-compatible relaxer with a .relax(structure, fmax, steps,
            verbose) method. If None, defaults to CHGNet StructOptimizer (CPU).
        fmax: Force convergence threshold in eV/Å.
        steps: Maximum number of relaxation steps.
        timeout_s: Per-structure wall-clock timeout in seconds (SIGALRM).
            Structures that time out are returned unrelaxed.

    Returns:
        List of relaxed pymatgen Structures, same length as input.
        Structures that fail or time out are returned unrelaxed (never None
        unless the input entry was None).
    """
    if relaxer is None:
        from chgnet.model.dynamics import StructOptimizer
        relaxer = StructOptimizer(use_device="cpu")

    relaxed = []
    for struct in structures:
        if struct is None:
            relaxed.append(None)
            continue
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_s)
        try:
            result = relaxer.relax(struct, fmax=fmax, steps=steps, verbose=False)
            relaxed.append(result["final_structure"])
        except (_Timeout, Exception):
            relaxed.append(struct)  # return unrelaxed on any failure
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    return relaxed
