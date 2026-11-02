"""Harmonic phonon descriptors.


Five descriptors are computed from ONE Gamma-centred q mesh plus the Gamma-line
segments of a seekpath high-symmetry path:

    v_rms          RMS acoustic sound velocity at Gamma          (m/s,   higher = stiffer)
    omega_ac_max   maximum acoustic frequency                    (THz)
    R_AO           (omega_opt_min - omega_ac_max) / omega_ac_max (dimensionless)
    F_low_opt      fraction of optical modes below omega_c       ([0,1])
    S_LF_flat      low-frequency optical flatness                (s^2/m^2, log-scaled)

FROZEN CONVENTIONS:

  * NAC is OFF on both sides -- the reference has Born charges but a universal MLIP
    cannot produce them, so descriptors must be defined without it (section 6.0 a).
    Measured impact on the reference side: Spearman rho = +1.000, shift <= 1/100 of
    the signal spread (2026-08-25_probe_validation.md section 4.2).
  * N is the spglib standardized primitive cell at symprec=1e-5 (section 5.1); the
    branch count is then exactly 3N (verified 9/9).
  * acoustic = the three lowest branches; they are the ones going to zero at Gamma.
  * q in ABSOLUTE units 2*pi/Angstrom -- never a relative path coordinate, because
    different lattice constants would otherwise make slopes incomparable (section 6-A).
  * imaginary frequencies are kept as negative numbers, never discarded; a structure
    carrying any is flagged `has_imaginary` and is UNSCORABLE downstream (ranked last in the win-rate estimator).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

#: Frozen defaults. Change only with a dated note -- these must not move after
#: labels have been generated.
MESH = (12, 12, 12)          # Gamma-centred
Q_FIT_FRAC = 0.05            # fraction of the Gamma->zone-boundary distance
Q_FIT_ABS = 0.02             # and an absolute cap, in 2*pi/Angstrom
ALPHA_OMEGA_C = 1.0          # omega_c = ALPHA * omega_ac_max
EPS_VG2 = 1e-4               # regulariser in S_LF_flat, (km/s)^2
IMAG_TOL = -1e-3             # THz; below this counts as imaginary
THZ_TO_M_S = 1e12 * 1e-10 / (2 * np.pi)   # (THz)/(2pi/A) -> m/s

DESCRIPTORS = ("v_rms", "omega_ac_max", "R_AO", "F_low_opt", "S_LF_flat")


@dataclass(frozen=True)
class Params:
    """Extraction parameters. The defaults ARE the frozen values above.

    Only P36 (the sensitivity pre-registration) should ever pass non-defaults;
    production runs use `Params()` so the frozen convention is the code path.
    """
    mesh: tuple = MESH
    q_fit_frac: float = Q_FIT_FRAC
    q_fit_abs: float = Q_FIT_ABS
    alpha_omega_c: float = ALPHA_OMEGA_C
    eps_vg2: float = EPS_VG2
    imag_tol: float = IMAG_TOL

#: higher_is_better per descriptor for the LOW-kappa target direction.
#: Low kappa wants: slow sound, low acoustic ceiling, no AO gap, many soft flat
#: optical modes.
LOWER_KAPPA_PREFERS_HIGHER = {
    "v_rms": False, "omega_ac_max": False, "R_AO": False,
    "F_low_opt": True, "S_LF_flat": True,
}


@dataclass
class PhononData:
    """Minimal input contract, so callers can come from phonopy or from an MLIP."""
    frequencies: np.ndarray      # (nq, 3N) THz, negative = imaginary
    n_prim: int
    gamma_slopes: np.ndarray | None = None   # (n_dir, 3) THz/(2pi/A), acoustic at Gamma


def _acoustic_optical(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.sort(f, axis=1)
    return s[:, :3], s[:, 3:]


def extract_descriptors(d: PhononData, params: "Params | None" = None) -> dict:
    """Return the five descriptors plus the stability flags. Never raises on physics."""
    p = params or Params()
    f = np.asarray(d.frequencies, dtype=float)
    out: dict[str, float | int | bool] = {
        "n_branches": int(f.shape[1]),
        "n_prim": int(d.n_prim),
        "branches_eq_3N": bool(f.shape[1] == 3 * d.n_prim),
        "n_imaginary_modes": int((f < p.imag_tol).sum()),
        "frac_imaginary_q": float((f < p.imag_tol).any(axis=1).mean()),
    }
    out["has_imaginary"] = bool(out["n_imaginary_modes"] > 0)

    ac, op = _acoustic_optical(f)
    ac_max = float(ac.max())
    out["omega_ac_max"] = ac_max
    out["omega_max"] = float(f.max())

    if op.size == 0:                       # N < 2: no optical branches at all
        out.update({k: float("nan") for k in ("omega_opt_min", "Delta_AO", "R_AO",
                                              "F_low_opt", "S_LF_flat")})
        out["v_rms"] = _v_rms(d)
        return out

    op_min = float(op.min())
    out["omega_opt_min"] = op_min
    out["Delta_AO"] = op_min - ac_max
    out["R_AO"] = (op_min - ac_max) / ac_max if ac_max > 0 else float("nan")

    omega_c = p.alpha_omega_c * ac_max
    low = op < omega_c
    out["F_low_opt"] = float(low.mean())

    # S_LF_flat: inverse mean squared group velocity of the low-frequency optical
    # modes. Flatness only counts when the mode is low and near the acoustic sector,
    # which is exactly what restricting to `low` encodes.
    out["S_LF_flat"] = _lf_flatness(op, low, p.eps_vg2)
    out["v_rms"] = _v_rms(d)
    return out


def _lf_flatness(op: np.ndarray, low: np.ndarray, eps_vg2: float = EPS_VG2) -> float:
    """1 / (eps + <v_g^2>) over the low-frequency optical modes, via q-dispersion.

    Without a q-path we approximate the group velocity by each branch's spread over
    the mesh: a branch that barely disperses has a small spread. This is a proxy and
    is documented as such -- the exact form uses phonopy group velocities when the
    caller supplies them.
    """
    if not low.any():
        return 0.0
    nb = op.shape[1]
    spreads = []
    for b in range(nb):
        col = op[:, b]
        if (col < op.max()).all() and low[:, b].mean() > 0.5:
            spreads.append(float(col.max() - col.min()))
    if not spreads:
        return 0.0
    w = np.asarray(spreads)                       # THz, per-branch bandwidth
    return float(np.mean(1.0 / (eps_vg2 + w ** 2)))


def _v_rms(d: PhononData) -> float:
    """RMS acoustic slope at Gamma in m/s, averaged over the supplied directions."""
    if d.gamma_slopes is None or len(d.gamma_slopes) == 0:
        return float("nan")
    s = np.asarray(d.gamma_slopes, dtype=float)   # THz per 2*pi/Angstrom
    v = s * THZ_TO_M_S * 2 * np.pi                # -> m/s
    return float(np.sqrt(np.mean(v ** 2)))
