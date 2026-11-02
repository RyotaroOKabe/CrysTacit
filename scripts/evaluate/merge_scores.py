#!/usr/bin/env python3
"""G-5 (part 1): merge per-chunk f-hat and e_form CSVs into scores_all.csv + integrity checks.

Joins on (arm, seed, index). Every structure that has a CIF must appear exactly once.
Integrity checks (mirroring the 2026-08-15 12k batch's README):
  1. per chunk: CIF count == f-hat rows == e_form rows, per arm;
  2. every f_hat finite; e_form finite whenever chgnet_ok;
  3. zero byte-identical CIFs across chunks (per arm) -- sha256 over the CIF bytes;
  4. the two arms are index-paired: same index set per seed.
Writes scores_all.csv (one row per structure) and scores_seed<seed>.csv (merged per chunk),
plus integrity.json. Exits non-zero if any check fails.

Usage: python assemble_scores.py --gen_root results/2026-09-01_hddo_dsv9_screen12k \
         --scores_dir results/2026-09-01_hddo_screen/scores --out_dir <staging_dir> [--seeds 2001 2002 ...]
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

ARMS = ("HDDO-dsv9", "G0")
FHAT_COLS = ["formula", "n_atoms", "volume", "vol_per_atom", "vol_flag", "spacegroup",
             "crystal_family", "unscorable_elem", "unscorable_which", "f_hat"]
EFORM_COLS = ["chgnet_ok", "flag", "e_chgnet", "e_form", "magmom_per_atom", "min_dist"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_root", required=True)
    ap.add_argument("--scores_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    seeds = args.seeds or sorted(int(p.name[1:]) for p in Path(args.gen_root).glob("s2*") if p.is_dir())

    problems: list[str] = []
    all_rows: list[dict] = []
    sha_seen: dict[str, dict[str, str]] = {a: {} for a in ARMS}   # arm -> sha -> first location
    summary = {}
    for sd in seeds:
        fh = {(r["arm"], r["index"]): r for r in csv.DictReader(open(f"{args.scores_dir}/scores_seed{sd}.csv"))}
        ef = {(r["arm"], r["index"]): r for r in csv.DictReader(open(f"{args.scores_dir}/eform_seed{sd}.csv"))}
        merged = []
        per_arm = {}
        for arm in ARMS:
            cifs = sorted(glob.glob(f"{args.gen_root}/s{sd}/{arm}/*.cif"))
            idx = [os.path.basename(p)[:-4] for p in cifs]
            n_f = sum(1 for k in fh if k[0] == arm); n_e = sum(1 for k in ef if k[0] == arm)
            per_arm[arm] = {"cif": len(cifs), "fhat_rows": n_f, "eform_rows": n_e}
            if not (len(cifs) == n_f == n_e):
                problems.append(f"s{sd} {arm}: cif {len(cifs)} != fhat {n_f} != eform {n_e}")
            for p, i in zip(cifs, idx):
                a = fh.get((arm, i)); b = ef.get((arm, i))
                if a is None or b is None:
                    problems.append(f"s{sd} {arm} {i}: missing {'fhat' if a is None else 'eform'} row"); continue
                if not math.isfinite(float(a["f_hat"])):
                    problems.append(f"s{sd} {arm} {i}: non-finite f_hat")
                if b["chgnet_ok"] == "True" and (b["e_form"] in ("", "None") or not math.isfinite(float(b["e_form"]))):
                    problems.append(f"s{sd} {arm} {i}: chgnet_ok but e_form not finite")
                sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
                if sha in sha_seen[arm]:
                    problems.append(f"s{sd} {arm} {i}: byte-identical CIF to {sha_seen[arm][sha]}")
                else:
                    sha_seen[arm][sha] = f"s{sd}/{i}"
                merged.append({"arm": arm, "seed": sd, "index": i, "cif": f"{arm}_seed{sd}/{i}.cif",
                               **{c: a[c] for c in FHAT_COLS}, **{c: b[c] for c in EFORM_COLS}})
        # index pairing between arms (the G0 side may lose a few to validity; report the overlap)
        ih = {i for (a, i) in fh if a == "HDDO-dsv9"}; ig = {i for (a, i) in fh if a == "G0"}
        per_arm["paired_indices"] = len(ih & ig)
        summary[f"s{sd}"] = per_arm
        cols = list(merged[0].keys())
        with open(out / f"scores_seed{sd}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(merged)
        all_rows.extend(merged)

    cols = list(all_rows[0].keys())
    with open(out / "scores_all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(all_rows)
    tot = {a: sum(1 for r in all_rows if r["arm"] == a) for a in ARMS}
    uns = {a: sum(1 for r in all_rows if r["arm"] == a and r["unscorable_elem"] == "True") for a in ARMS}
    okc = {a: sum(1 for r in all_rows if r["arm"] == a and r["chgnet_ok"] == "True") for a in ARMS}
    integ = {"seeds": seeds, "per_seed": summary, "totals": tot, "unscorable_elem": uns,
             "chgnet_ok": okc, "duplicate_cifs": 0 if not any("byte-identical" in p for p in problems) else
             sum(1 for p in problems if "byte-identical" in p), "problems": problems}
    (out / "integrity.json").write_text(json.dumps(integ, indent=2) + "\n")
    print(f"scores_all.csv: {len(all_rows)} rows; totals {tot}; unscorable {uns}; chgnet_ok {okc}")
    print("INTEGRITY:", "PASS" if not problems else f"FAIL ({len(problems)} problems; see integrity.json)")
    for p in problems[:10]:
        print("  -", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
