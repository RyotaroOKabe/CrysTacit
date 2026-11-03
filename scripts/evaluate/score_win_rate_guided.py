#!/usr/bin/env python3
"""Label-set ablation: function-based WR vs G0 (one-time, 2026-08-31).

The registered secondary (function side) of the frozen pre-registration
(P56-P59). It never gates the human endpoints.

Sibling of scripts/run_hddo_wr.py; all statistics
are delegated to the calibrated scripts/paired_wr.py.

⚠️ BLINDING DISCIPLINE: per-arm win rates are NOT printed to
stdout. paired_wr.py's console output is redirected to run.log; stdout here
carries only adoption counts and QA booleans. The rater must not see per-arm
function WRs before finishing the ds-v12 pass.

Steps
  1. vpa <= 100 flags for the 7 HDDO label-set groups, computed from the
     staging CIFs (method validated 0-mismatch vs the flags, 2026-08-22);
     G0-s42/43/44 and HDDO-comb-s42 flags reused from the 2026-08-25 run.
  2. one merged scores CSV: 7 HDDO groups + G0-s42 (renamed from arm=G0) +
     G0-s43/44 + HDDO-comb-s42 (renamed from group HDDO-s42 of the 08-25
     share), plus pooled groups (dsv9 / c200pv / G0) with index offsets
     s42 +0 / s43 +1000 / s44 +2000.
  3. paired_wr.py at --primary w0.2 / w0.5 / w1.0 -> three JSONs (sealed).

Run:  PYTHONNOUSERSITE=1 <mat_gen_all python> scripts/run_labelset_wr.py
Outputs: results/2026-08-31_labelset_wr/{volume_flags_labelset.csv,
         merged_scores.csv, volume_flags_merged.csv, paired_wr_w*.json, run.log}
"""

from __future__ import annotations
import argparse

import csv
import glob
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CRYSTALPREF_DATA", "data"))
SHARE = DATA / "scores/hddo_labelsets_W_20260831"
SHARE_COMB = DATA / "scores/hddo_flatband_W_20260825"
STAGING = DATA / "generated/hddo_label_sets_staging_2026-08-24"
PRIOR_FLAGS = REPO / "results/2026-08-25_hddo_external_wr/volume_flags.csv"
OUT = REPO / "results/2026-08-31_labelset_wr"
VPA_MAX = 100.0
OFF = {"s42": 0, "s43": 1000, "s44": 2000}
FIELDS = ["group", "index", "cif", "W_w1.0", "W_w0.5", "W_w0.2", "in_window_w1.0",
          "in_window_w0.5", "in_window_w0.2", "ef_ref", "ef_corrected", "status", "fail_reason"]

HDDO_GROUPS = {  # group in ro_W_hamgnn.csv -> staging CIF dir
    f"HDDO-{arm}-{s}": STAGING / f"HDDO__{arm}__pref-guided__{s}"
    for arm in ("dsv9", "dsv8", "c200pv") for s in ("s42", "s43", "s44")
    if not (arm == "dsv8" and s != "s42")
}
POOL_FAMS = {"HDDO-dsv9": "HDDO-dsv9-pool", "HDDO-c200pv": "HDDO-c200pv-pool", "G0": "G0-pool"}


def main() -> int:
    global SHARE, SHARE_COMB, STAGING, PRIOR_FLAGS, OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--share", type=Path, default=SHARE)
    ap.add_argument("--share_comb", type=Path, default=SHARE_COMB)
    ap.add_argument("--staging", type=Path, default=STAGING)
    ap.add_argument("--prior_flags", type=Path, default=PRIOR_FLAGS)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    SHARE = a.share
    SHARE_COMB = a.share_comb
    STAGING = a.staging
    PRIOR_FLAGS = a.prior_flags
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)

    # --- 1. vpa flags for the new HDDO structures ---
    warnings.filterwarnings("ignore")
    from pymatgen.core import Structure

    vf = OUT / "volume_flags_labelset.csv"
    n = nf = 0
    with vf.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "index", "natoms", "vol_A3", "vpa", "flagged"])
        for g, d in sorted(HDDO_GROUPS.items()):
            for p in sorted(glob.glob(str(d / "*.cif"))):
                s = Structure.from_file(p)
                vpa = s.volume / len(s)
                fl = vpa > VPA_MAX
                w.writerow([g, os.path.basename(p)[:-4], len(s), f"{s.volume:.3f}",
                            f"{vpa:.3f}", fl])
                n += 1
                nf += fl
    print(f"[1] vpa flags: {n} HDDO structures parsed, {nf} flagged (vpa > {VPA_MAX})")

    # --- 2. merged scores ---
    rows: list[dict] = []

    def ingest(path: Path, key: str, rename: dict[str, str], allowed: set[str]) -> int:
        """`allowed` is the post-rename group whitelist PER SOURCE -- the 08-25
        share also carries G0-s43/44 rows (verbatim-identical to the reuse CSV,
        verified 0 mismatches), which must not be ingested twice."""
        k0 = len(rows)
        for r in csv.DictReader(path.open(newline="")):
            g = rename.get(r[key], r[key])
            if g in allowed:
                d = {c: r.get(c, "") for c in FIELDS}
                d["group"] = g
                rows.append(d)
        return len(rows) - k0

    c1 = ingest(SHARE / "ro_W_hamgnn.csv", "group", {}, set(HDDO_GROUPS))
    c2 = ingest(SHARE / "g0_s42_reused_from_j2.csv", "arm", {"G0": "G0-s42"}, {"G0-s42"})
    c3 = ingest(SHARE / "g0_s4344_reused_from_20260824.csv", "group", {}, {"G0-s43", "G0-s44"})
    c4 = ingest(SHARE_COMB / "ro_W_hamgnn.csv", "group", {"HDDO-s42": "HDDO-comb-s42"},
                {"HDDO-comb-s42"})
    print(f"[2] scores ingested: labelset {c1}, G0-s42 {c2}, G0-s43/44 {c3}, comb-s42 {c4}")

    pooled = []
    for r in rows:
        fam, seed = r["group"].rsplit("-", 1)
        if fam in POOL_FAMS and seed in OFF:
            d = dict(r)
            d["group"] = POOL_FAMS[fam]
            d["index"] = str(OFF[seed] + int(r["index"]))
            pooled.append(d)
    with (OUT / "merged_scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows + pooled)

    # --- flags: new + reused (G0 + comb), plus pool mirrors ---
    flags: list[tuple[str, str, str]] = []
    for r in csv.DictReader(vf.open()):
        flags.append((r["group"], r["index"], r["flagged"]))
    for r in csv.DictReader(PRIOR_FLAGS.open()):
        g = {"HDDO-s42": "HDDO-comb-s42"}.get(r["group"], r["group"])
        if g in ("G0-s42", "G0-s43", "G0-s44", "HDDO-comb-s42"):
            flags.append((g, r["index"], r["flagged"]))
    with (OUT / "volume_flags_merged.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "index", "flagged"])
        for g, i, fl in flags:
            w.writerow([g, i, fl])
            fam, seed = g.rsplit("-", 1)
            if fam in POOL_FAMS and seed in OFF:
                w.writerow([POOL_FAMS[fam], OFF[seed] + int(i), fl])
    print(f"[2] flags merged: {len(flags)} structure rows (+pool mirrors)")

    # --- 3. paired_wr at three windows, stdout sealed into run.log ---
    contrasts = (
        [f"HDDO-dsv9-{s}:G0-{s}" for s in OFF] + ["HDDO-dsv9-pool:G0-pool"]
        + [f"HDDO-c200pv-{s}:G0-{s}" for s in OFF] + ["HDDO-c200pv-pool:G0-pool"]
        + ["HDDO-dsv8-s42:G0-s42", "HDDO-dsv9-s42:HDDO-comb-s42"]
    )
    log = (OUT / "run.log").open("w")
    for prim in ("w0.2", "w0.5", "w1.0"):
        cmd = [sys.executable, str(REPO / "scripts/evaluate/paired_win_rate.py"),
               "--scores", str(OUT / "merged_scores.csv"),
               "--volume_flags", str(OUT / "volume_flags_merged.csv"),
               "--primary", prim, "--out", str(OUT / f"paired_wr_{prim}.json")]
        for c in contrasts:
            cmd += ["--contrast", c]
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(f"[3] paired_wr --primary {prim}: exit {r.returncode} (output sealed in run.log)")
        if r.returncode:
            return 1
    log.close()

    # --- adoption accounting (pair counts only -- safe to print) ---
    flagged = {(g, i) for g, i, fl in flags if fl == "True"}
    ok: dict[tuple[str, str], bool] = {}
    for r in rows:
        ok[(r["group"], r["index"])] = r["status"] == "OK"
    idx = {}
    for r in rows:
        idx.setdefault(r["group"], set()).add(r["index"])
    print("\n=== adoption accounting (pairs; both-OK minus vpa-flagged) ===")
    for spec in contrasts:
        if "pool" in spec:
            continue
        a, b = spec.split(":")
        common = idx.get(a, set()) & idx.get(b, set())
        n_ok = sum(1 for i in common if ok.get((a, i)) and ok.get((b, i)))
        n_ad = sum(1 for i in common if ok.get((a, i)) and ok.get((b, i))
                   and (a, i) not in flagged and (b, i) not in flagged)
        print(f"  {spec:34s} both-OK {n_ok:>3}  adopted {n_ad:>3}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
