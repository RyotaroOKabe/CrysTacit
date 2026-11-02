"""Adapter: NIMS `phonopy_params.yaml` -> PhononData.

Everything here follows the frozen conventions in `descriptors.py`:
NAC OFF, Gamma-centred mesh, q in absolute 2*pi/Angstrom, imaginary modes kept.
"""
from __future__ import annotations

import logging
import lzma
import shutil
from pathlib import Path

import numpy as np

from dpo.phonon.descriptors import Params, PhononData, extract_descriptors

logger = logging.getLogger(__name__)
N_FIT = 6            # sample points along each Gamma direction


def _unpack(record_dir: Path) -> Path:
    y = record_dir / "phonopy_params.yaml"
    if not y.exists():
        src = record_dir / "phonopy_params.yaml.xz"
        with lzma.open(src) as f, open(y, "wb") as g:
            shutil.copyfileobj(f, g)
    return y


def _gamma_directions(ph) -> list[np.ndarray]:
    """High-symmetry directions leaving Gamma, in reduced primitive coordinates."""
    try:
        import seekpath
        p = ph.primitive
        res = seekpath.get_path((p.cell, p.scaled_positions, p.numbers), with_time_reversal=True)
        pts, dirs = res["point_coords"], []
        for a, b in res["path"]:
            if a == "GAMMA" and b in pts:
                dirs.append(np.asarray(pts[b], dtype=float))
            elif b == "GAMMA" and a in pts:
                dirs.append(np.asarray(pts[a], dtype=float))
        uniq = []
        for d in dirs:
            if np.linalg.norm(d) > 1e-8 and not any(
                    np.allclose(d / np.linalg.norm(d), u, atol=1e-6) for u in uniq):
                uniq.append(d / np.linalg.norm(d))
        return uniq
    except Exception as e:                       # seekpath can fail on odd cells
        logger.debug("seekpath failed (%s); falling back to cartesian axes", e)
        return [np.array(v, dtype=float) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]


def gamma_acoustic_slopes(ph, p: Params | None = None) -> np.ndarray:
    """(n_dir, 3) acoustic slopes at Gamma in THz per (2*pi/Angstrom)."""
    par = p or Params()
    prim = ph.primitive
    B = np.linalg.inv(prim.cell).T                  # reciprocal basis WITHOUT 2*pi
    dirs = _gamma_directions(ph)
    slopes = []
    for d in dirs:
        # |q| in absolute 2*pi/Angstrom for a unit step of the reduced direction
        scale = np.linalg.norm(d @ B)
        if scale < 1e-12:
            continue
        qmax = min(par.q_fit_abs, par.q_fit_frac * 0.5 * scale) / scale   # reduced units
        ts = np.linspace(qmax / N_FIT, qmax, N_FIT)
        qs = [(t * d).tolist() for t in ts]
        ph.run_band_structure([qs], with_eigenvectors=False)
        f = np.array(ph.get_band_structure_dict()["frequencies"][0])   # (N_FIT, 3N)
        qabs = ts * scale
        ac = np.sort(f, axis=1)[:, :3]
        # slope through the origin: omega = v * |q|
        slopes.append([float(np.sum(qabs * ac[:, b]) / np.sum(qabs ** 2)) for b in range(3)])
    return np.asarray(slopes) if slopes else np.zeros((0, 3))


def load_record(record_dir: Path, with_slopes: bool = True,
                p: Params | None = None) -> PhononData:
    """NIMS record directory -> PhononData (NAC OFF)."""
    import phonopy
    par = p or Params()
    y = _unpack(Path(record_dir))
    ph = phonopy.load(str(y), is_nac=False, produce_fc=True, log_level=0)
    ph.run_mesh(list(par.mesh), is_gamma_center=True, with_eigenvectors=False)
    f = np.asarray(ph.get_mesh_dict()["frequencies"], dtype=float)
    slopes = gamma_acoustic_slopes(ph, par) if with_slopes else None
    return PhononData(frequencies=f, n_prim=len(ph.primitive), gamma_slopes=slopes)


def phonon_data_from_phonopy(ph, with_slopes: bool = True,
                             p: Params | None = None) -> PhononData:
    """Loaded Phonopy object (force constants already produced) -> PhononData.

    This is load_record() with the file reading removed. P44 needs it so that the MLIP
    side and the DFT side run the SAME code from the phonopy object onward -- the mesh,
    the slope fit and the descriptor definitions must not fork by provenance.
    """
    par = p or Params()
    ph.run_mesh(list(par.mesh), is_gamma_center=True, with_eigenvectors=False)
    f = np.asarray(ph.get_mesh_dict()["frequencies"], dtype=float)
    slopes = gamma_acoustic_slopes(ph, par) if with_slopes else None
    return PhononData(frequencies=f, n_prim=len(ph.primitive), gamma_slopes=slopes)


def descriptors_from_phonopy(ph, p: Params | None = None) -> dict:
    par = p or Params()
    return extract_descriptors(phonon_data_from_phonopy(ph, p=par), par)


def descriptors_for_record(record_dir: Path, p: Params | None = None) -> dict:
    par = p or Params()
    return extract_descriptors(load_record(record_dir, p=par), par)
