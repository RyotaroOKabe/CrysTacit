"""Extract the five phonon descriptors over the joined record set.

Type: one-time (task-specific). Pure CPU -- no network, so this is a NORMAL compute
job (unlike the fetch jobs, which need xfer for internet access).

Input : <CFS>/phonon/nims/records/<mp_id>/phonopy_params.yaml.xz
Output: results/2026-08-25_phonon_preference/descriptors.parquet
        one row per material: the five descriptors + stability flags + kappa_L

Conventions are frozen in src/dpo/phonon/descriptors.py (NAC off, Gamma-centred
12x12x12 mesh, q in absolute 2*pi/Angstrom, imaginary modes kept as negative).

Run:
    python scripts/prepare/extract_phonon_descriptors.py --records <records_dir> --out <descriptors.parquet>
"""
import argparse
import logging
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

REC = Path(os.environ.get("CRYSTACIT_DATA", "data")) / "phonon/nims/records"
CORE = Path("data/phonon/phonix/phonix_core.parquet")
OUT = Path("results/2026-08-25_phonon_preference/descriptors.parquet")


def one(d: str) -> dict:
    sys.path.insert(0, "src")
    from dpo.phonon.from_phonopy import descriptors_for_record
    p = Path(d)
    try:
        r = descriptors_for_record(p)
        r["mp_id"] = p.name
        r["error"] = None
    except Exception as e:                       # a record that will not parse is data, not a crash
        r = {"mp_id": p.name, "error": f"{type(e).__name__}: {e}"[:200]}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=REC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    logger.info("output: %s   workers=%d", a.out.resolve(), a.workers)

    dirs = sorted(str(p) for p in a.records.iterdir()
                  if p.is_dir() and (p / "phonopy_params.yaml.xz").exists())
    if a.limit:
        dirs = dirs[:a.limit]
    logger.info("records: %d", len(dirs))

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one, d): d for d in dirs}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 250 == 0:
                el = time.time() - t0
                logger.info("  %5d/%d  %.1f rec/s  eta %.0f min",
                            i, len(dirs), i / el, (len(dirs) - i) / (i / el) / 60)

    df = pd.DataFrame(rows)
    nerr = int(df.error.notna().sum())
    logger.info("\nfailed records: %d/%d", nerr, len(df))
    if nerr:
        logger.warning("  examples: %s", df[df.error.notna()].error.head(3).tolist())

    core = pq.ParquetFile(CORE).read(
        columns=["mp_id", "formula", "spg_number", "natoms_prim",
                 "klat[W/mK]", "kp[W/mK]", "kc[W/mK]"]).to_pandas()
    df = df.merge(core, on="mp_id", how="left")
    df.to_parquet(a.out, index=False)
    logger.info("wrote %s  (%d rows, %.1f min)", a.out, len(df), (time.time() - t0) / 60)

    ok = df[df.error.isna()]
    logger.info("\n=== summary (%d parsed) ===", len(ok))
    logger.info("  branches == 3N          : %d/%d", int(ok.branches_eq_3N.sum()), len(ok))
    logger.info("  dynamically unstable    : %d (%.1f%%)",
                int(ok.has_imaginary.sum()), 100 * ok.has_imaginary.mean())
    for c in ("v_rms", "omega_ac_max", "R_AO", "F_low_opt", "S_LF_flat"):
        s = ok[c].describe()
        logger.info("  %-13s median=%10.4g  p05=%10.4g  p95=%10.4g  NaN=%d",
                    c, ok[c].median(), ok[c].quantile(.05), ok[c].quantile(.95),
                    int(ok[c].isna().sum()))


if __name__ == "__main__":
    main()
