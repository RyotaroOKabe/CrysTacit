"""P46 scoring: phonon descriptors for generated CIFs, via the Gate E instrument.

Type:   one-time (task-specific).

Instrument settings all come from P49's verdict and are NOT free parameters here:
MatterSim v1.0.0-5M (highest mean `a`), acoustic sum rule ON (P49 established that
leaving it off makes the stability flag read numerical noise), and the same relaxation /
displacement / mesh / extractor as the reference side.

SUPERCELL. The reference runs reused `trans_conv2sc` from the DFT record; a generated
structure has no record, so a frozen rule is used that depends only on the cell
dimensions -- never on which arm produced it:

    n_i = ceil(15.0 / a_i),  then shrink the largest n_i until N_sc <= 320

calibrated against the reference corpus (natoms_sc median 108, p90 144, max 306).

    python .../p46_score_generated.py --arm G0 --cifs <dir> --out <dir>
"""
import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, "src")
L_TARGET = 15.0        # Angstrom
MAX_NSC = 320
MODEL = "mattersim"    # P49 verdict
REF_ELEMENTS = Path("results/2026-08-27_p46_scored/reference_elements.json")


def supercell_matrix(atoms) -> np.ndarray:
    """Diagonal supercell from the cell dimensions alone."""
    a = np.linalg.norm(np.asarray(atoms.get_cell()), axis=1)
    n = np.maximum(1, np.ceil(L_TARGET / np.maximum(a, 1e-6))).astype(int)
    while len(atoms) * int(np.prod(n)) > MAX_NSC and n.max() > 1:
        n[int(np.argmax(n))] -= 1
    return np.diag(n)


def load_reference_elements() -> set:
    """The chemistry Gate E was actually measured on.

    Outside it the instrument has no validated accuracy -- and it is also where MatterSim
    throws a CUDA device-side assert, which poisons the context for every later structure
    in the process. Skipping is the correct scope, not a workaround.
    """
    return set(json.loads(REF_ELEMENTS.read_text())["elements"])


def score_one(cif: Path, calc, allowed: set) -> dict:
    from ase.io import read
    from dpo.phonon.descriptors import IMAG_TOL, Params
    from dpo.phonon.from_phonopy import descriptors_from_phonopy, phonon_data_from_phonopy
    from dpo.phonon.mlip_fc2 import fc2_phonopy, relax

    rec = {"index": int(cif.stem)}
    t0 = time.time()
    try:
        atoms = read(str(cif))
        rec["n_prim"] = len(atoms)
        rec["formula"] = atoms.get_chemical_formula()
        outside = sorted(set(atoms.get_chemical_symbols()) - allowed)
        if outside:
            rec.update(error="outside_validated_element_space",
                       outside_elements=outside, sec=time.time() - t0)
            return rec

        atoms, converged, nsteps = relax(atoms, calc)
        rec.update(relax_steps=nsteps, converged=converged)
        if not converged:
            rec.update(error="relax_not_converged", sec=time.time() - t0)
            return rec

        smat = supercell_matrix(atoms)
        rec["supercell_diag"] = [int(x) for x in np.diag(smat)]
        rec["n_sc"] = int(len(atoms) * np.prod(np.diag(smat)))

        ph = fc2_phonopy(atoms, smat, calc, enforce_asr=True)   # P49: ASR ON
        d = descriptors_from_phonopy(ph, Params())
        rec["descriptors"] = {k: (float(v) if v is not None and np.isfinite(v) else None)
                              for k, v in d.items()}
        f = phonon_data_from_phonopy(ph, with_slopes=False, p=Params()).frequencies
        rec["min_freq"] = float(np.nanmin(f))
        rec["has_imaginary"] = bool(np.nanmin(f) < IMAG_TOL)
    except Exception as e:                                       # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    rec["sec"] = time.time() - t0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="label, e.g. G0 / omega_ac_max / R_AO")
    ap.add_argument("--cifs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="pilot: score only the first N")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    cifs = sorted(a.cifs.glob("*.cif"))
    if a.limit:
        cifs = cifs[: a.limit]

    # Rows are appended to a JSONL as they are computed, and an existing JSONL is resumed
    # from. Job 57649068 died at 62/209 with `double free or corruption` -- a native crash
    # inside the phonopy/torch stack that no Python handler can catch -- and took every
    # completed row with it. Incremental output makes a rerun cost only the crash itself.
    jsonl = a.out / f"{a.arm}_rows.jsonl"
    attempted_f = a.out / f"{a.arm}_attempted.txt"
    done = {}
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["index"]] = r
        logger.info("resuming: %d rows already on disk", len(done))
    # An index that was attempted but never produced a row killed the process natively
    # (heap corruption inside phonopy/torch -- job 57649068 and 57650650 both died that
    # way, at the same structure). Without this it would be retried forever. Record it as
    # its own failure mode instead: the structure is real data, the crash is the finding.
    crashed = set()
    if attempted_f.exists():
        for line in attempted_f.read_text().splitlines():
            if line.strip() and int(line) not in done:
                crashed.add(int(line))
    if crashed:
        logger.warning("skipping %d structure(s) that crashed the process natively: %s",
                       len(crashed), sorted(crashed)[:8])
        for idx in crashed:
            done[idx] = {"index": idx, "arm": a.arm, "sec": 0.0,
                         "error": "native_crash_skipped"}
    logger.info("%s: %d CIFs from %s", a.arm, len(cifs), a.cifs)

    allowed = load_reference_elements()
    logger.info("  validated element space: %d elements", len(allowed))
    from dpo.phonon.mlip_fc2 import make_calculator
    t0 = time.time()
    calc = make_calculator(MODEL, device=a.device)
    logger.info("  %s calculator ready in %.1f s", MODEL, time.time() - t0)

    rows = []
    fh = jsonl.open("a")
    af = attempted_f.open("a")
    for i, c in enumerate(cifs):
        idx = int(c.stem)
        if idx in done:
            rows.append(done[idx])
            continue
        af.write(f"{idx}\n")
        af.flush()
        r = score_one(c, calc, allowed)
        r["arm"] = a.arm
        rows.append(r)
        fh.write(json.dumps(r) + "\n")
        fh.flush()
        if i % 25 == 0 or r.get("error"):
            logger.info("  [%3d/%3d] %-8s N=%-3s sc=%-4s %6.1f s  %s", i + 1, len(cifs),
                        c.stem, r.get("n_prim", "?"), r.get("n_sc", "?"), r["sec"],
                        r.get("error", "ok"))

    fh.close()
    af.close()
    ok = [r for r in rows if not r.get("error")]
    t = np.array([r["sec"] for r in rows], dtype=float) if rows else np.array([0.0])
    logger.info("done: ok %d/%d  median %.1f s  total %.1f min",
                len(ok), len(rows), float(np.median(t)), t.sum() / 60)
    if ok:
        nsc = [r["n_sc"] for r in ok]
        logger.info("  n_sc: median %d  min %d  max %d  (reference corpus median 108)",
                    int(np.median(nsc)), min(nsc), max(nsc))

    out = a.out / f"{a.arm}_scored.json"
    out.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "arm": a.arm, "model": MODEL, "enforce_asr": True,
        "supercell_rule": {"L_target": L_TARGET, "max_nsc": MAX_NSC, "diagonal": True},
        "n_cifs": len(rows), "n_ok": len(ok),
        "n_outside_element_space": sum(1 for r in rows
                                       if r.get("error") == "outside_validated_element_space"),
        "rows": rows,
    }, indent=2))
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
