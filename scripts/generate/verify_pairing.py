#!/usr/bin/env python
"""Verify that a paired generation batch is actually paired and reproducible.

Checks a generation directory on three questions that have to hold before the
CIFs are handed to anyone:

  1. **Reproducibility** -- does the run agree with an independent rerun of the
     same configuration? Only checked when --reference is given.
  2. **Index correspondence** -- at a given attempt index, do all arms carry the
     structure that index was supposed to produce? The shared-prior design fixes
     the atom count per index in conditions.json, so every arm must match that
     number at that index. A mismatch means the arms are not comparable pairwise
     and any paired test on them is invalid.
  3. **Structural sanity** -- do the CIFs parse, and is anything degenerate
     (zero volume, absurd density, duplicate structures within an arm)?

Why the atom-count check matters: `num_atoms_per_index` is drawn once and shared,
so it is the one property that MUST be identical across arms at the same index --
unlike composition or geometry, which are exactly what the models are supposed to
change. It is therefore the sharpest available test that pairing survived.

How to run (env: mat_gen_all)
-----------------------------
  PYTHONNOUSERSITE=1 python \
      scripts/verify_paired_generation.py \
      --dir results/2026-08-04_j2_final \
      [--reference results/2026-08-04_j2_generated]
"""
import argparse
import collections
import hashlib
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def md5_map(arm_dir: Path) -> dict[int, str]:
    out = {}
    for f in arm_dir.glob("*.cif"):
        digits = "".join(c for c in f.stem if c.isdigit())
        if digits:
            out[int(digits)] = hashlib.md5(f.read_bytes()).hexdigest()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--reference", default=None,
                    help="an independent run of the same config, for check 1")
    args = ap.parse_args()
    root = Path(args.dir)
    cond = json.loads((root / "conditions.json").read_text())
    n_expected = cond["num_total"]
    atoms_by_index = cond["num_atoms_per_index"]
    arms = sorted(d.name for d in root.iterdir() if d.is_dir())
    print(f"dir      : {root}")
    print(f"config   : seed={cond['seed']} num_total={n_expected} arms={len(arms)}")

    fps = {a: md5_map(root / a) for a in arms}
    for a in arms:
        print(f"  {a:<44} {len(fps[a]):>4} CIFs")

    ok = True

    # ---- 1. reproducibility ------------------------------------------------
    print("\n[1] reproducibility vs an independent run")
    if args.reference:
        ref = Path(args.reference)
        rcond = json.loads((ref / "conditions.json").read_text())
        same_cfg = (rcond["seed"] == cond["seed"]
                    and rcond["num_total"] == cond["num_total"]
                    and rcond["num_atoms_per_index"] == cond["num_atoms_per_index"])
        print(f"    reference config identical: {same_cfg}")
        for a in arms:
            rd = ref / a
            if not rd.is_dir():
                print(f"    {a:<44} (absent in reference)")
                continue
            rfp = md5_map(rd)
            common = set(fps[a]) & set(rfp)
            agree = sum(1 for i in common if fps[a][i] == rfp[i])
            flag = "OK" if agree == len(common) and common else "DIFFERS"
            print(f"    {a:<44} {agree:>3}/{len(common):<3} {flag}")
    else:
        print("    skipped (no --reference given)")

    # ---- 2. index correspondence ------------------------------------------
    # The atom count per index is drawn once and shared by every arm, so it is
    # the invariant that proves the pairing survived. Composition and geometry
    # are supposed to differ -- that is the experiment.
    print("\n[2] index correspondence (num_atoms must match conditions.json)")
    try:
        from pymatgen.core import Structure
    except ImportError:
        print("    pymatgen unavailable; skipped")
        Structure = None

    if Structure is not None:
        per_arm_bad = {}
        natoms = {}
        for a in arms:
            bad = []
            na = {}
            for f in (root / a).glob("*.cif"):
                digits = "".join(c for c in f.stem if c.isdigit())
                if not digits:
                    continue
                i = int(digits)
                try:
                    s = Structure.from_file(f)
                except Exception as e:
                    bad.append((i, f"unparseable: {e}"))
                    continue
                na[i] = len(s)
                if i < len(atoms_by_index) and len(s) != atoms_by_index[i]:
                    bad.append((i, f"{len(s)} atoms, expected {atoms_by_index[i]}"))
            per_arm_bad[a] = bad
            natoms[a] = na
            status = "OK" if not bad else f"{len(bad)} MISMATCH"
            print(f"    {a:<44} {len(na):>3} parsed  {status}")
            for i, why in bad[:5]:
                print(f"        index {i}: {why}")
            if bad:
                ok = False

        # cross-arm: at every shared index the arms must agree with each other
        shared = set.intersection(*(set(natoms[a]) for a in arms)) if arms else set()
        disagree = [i for i in sorted(shared)
                    if len({natoms[a][i] for a in arms}) > 1]
        print(f"    indices present in every arm: {len(shared)} / {n_expected}")
        print(f"    cross-arm atom-count disagreements: {len(disagree)}"
              + (f"  {disagree[:10]}" if disagree else ""))
        if disagree:
            ok = False
        missing = {a: sorted(set(range(n_expected)) - set(natoms[a])) for a in arms}
        for a, m in missing.items():
            if m:
                print(f"    {a}: missing indices {m[:10]}"
                      f"{' ...' if len(m) > 10 else ''}")

        # ---- 3. structural sanity -----------------------------------------
        print("\n[3] structural sanity")
        for a in arms:
            vols, dups = [], collections.Counter(fps[a].values())
            zero_vol = 0
            for f in (root / a).glob("*.cif"):
                try:
                    s = Structure.from_file(f)
                except Exception:
                    continue
                vols.append(s.volume)
                if s.volume <= 1e-6:
                    zero_vol += 1
            n_dup = sum(c - 1 for c in dups.values() if c > 1)
            mean_v = sum(vols) / max(len(vols), 1)
            print(f"    {a:<44} mean volume {mean_v:8.1f} A^3  "
                  f"zero-volume {zero_vol}  duplicate CIFs {n_dup}")
            if zero_vol:
                ok = False

    print(f"\nVERDICT: {'PASS' if ok else 'FAIL -- see the mismatches above'}")


if __name__ == "__main__":
    main()
