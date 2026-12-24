"""Build same-N preference pairs from the phonon descriptors (P37 input).

Type  : one-time (task-specific).

WHY THE STRUCTURE COMES FROM PHONOPY, NOT FROM THE PHONIX `structure` COLUMN
---------------------------------------------------------------------------
Measured 2026-08-25: for mp-865101 (NaLi2Bi, Fm-3m) the phonix `structure` JSON holds
the CONVENTIONAL cell (16 atoms) while `natoms_prim` is 4 and the phonopy primitive
cell is 4. Building crystal dicts from that column would put the wrong N on some
materials and silently break same-N pairing -- the one non-negotiable constraint.
So the crystal dict is taken from the phonopy primitive cell, which is by construction
the same cell that produced the descriptors and whose branch count is 3N.

Output (canonical schema, matching data/preference_pairs/*/flip00/folds/):
    fold{k}_phonon_{descriptor}.pt = {"pairs": [...], "mode", "property", "contamination"}
    pair = {winner_crystal, loser_crystal, winner_score, loser_score, margin,
            property, stratum, stratum_range, mp_id_w, mp_id_l, fold}

Deviation from the eps line, deliberate: that line split by PAIR
(`split_unit: "pair"` in its provenance). Here the split is by MATERIAL, because a
material appears in many pairs and pair-level splitting leaks it across folds
.

Run:
    python scripts/prepare/build_phonon_pairs.py --desc <descriptors.parquet> --out <out_dir>
"""
import argparse
import json
import logging
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

REC = Path(os.environ.get("CRYSTACIT_DATA", "data")) / "phonon/nims/records"
DESC = Path("results/2026-08-25_phonon_preference/descriptors.parquet")
OUT = Path("data/preference_pairs/phonon_2026-08")
FIVE = ["v_rms", "omega_ac_max", "R_AO", "F_low_opt", "S_LF_flat"]
NFOLD, SEED, MIN_N = 5, 42, 4
TIE_FRAC = 0.10          # drop pairs with normalized_margin < 0.10
MAX_PER_STRATUM = 4000


def primitive_crystal(mp_id: str) -> dict | None:
    """phonopy primitive cell -> canonical crystal dict (the cell that made the descriptors)."""
    sys.path.insert(0, "src")
    import phonopy
    from dpo.phonon.from_phonopy import _unpack
    try:
        ph = phonopy.load(str(_unpack(REC / mp_id)), is_nac=False,
                          produce_fc=False, log_level=0)
        p = ph.primitive
        cell = np.asarray(p.cell, dtype=float)
        lengths = np.linalg.norm(cell, axis=1)
        cosang = [np.dot(cell[(i + 1) % 3], cell[(i + 2) % 3]) /
                  (lengths[(i + 1) % 3] * lengths[(i + 2) % 3]) for i in range(3)]
        angles = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        return {
            "mp_id": mp_id,
            "crystal": {
                "frac_coords": np.asarray(p.scaled_positions, dtype=np.float32),
                "atom_types": np.asarray(p.numbers, dtype=np.int64),
                "lengths": lengths.astype(np.float32),
                "angles": angles.astype(np.float32),
                "num_atoms": len(p),
            },
        }
    except Exception as e:
        logger.warning("  %s: %s", mp_id, str(e)[:80])
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", type=Path, default=DESC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--match_strata", default="",
                    help="comma list of extra within-N strata to match on: mass, volume. "
                         "P50: blocking BOTH removes the two routes the sampler actually "
                         "took (heavier atoms, bigger cell). This is not confound removal "
                         "-- it is the question 'what is left when neither is available'.")
    ap.add_argument("--max_n", type=int, default=0,
                    help="Phase 3: cap the primitive cell size. The generator was pre-trained "
                         "on MP-20, whose cells top out at N=20 (measured 2026-08-26), and the "
                         "same-N constraint means a pair's N is the N the generator must emit.")
    ap.add_argument("--tie_frac", type=float, default=TIE_FRAC,
                    help="P43b passes 0.0 to match P33 v3, which had no margin cut")
    ap.add_argument("--extra", type=Path, default=None,
                    help="parquet with mp_id + extra label columns, left-joined onto the "
                         "descriptor table (P43: ef_labels.parquet)")
    ap.add_argument("--only", default=None,
                    help="comma list of columns to build instead of the five descriptors")
    a = ap.parse_args()
    cols = a.only.split(",") if a.only else FIVE
    (a.out / "folds").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(a.desc)
    df = df[df.error.isna() & ~df.has_imaginary & (df.n_prim >= MIN_N)].copy()
    logger.info("materials after stability + N>=%d filter: %d", MIN_N, len(df))
    if a.max_n:
        before = len(df)
        df = df[df.n_prim <= a.max_n].copy()
        logger.info("  N <= %d cap: %d -> %d materials (%.1f%%)",
                    a.max_n, before, len(df), 100 * len(df) / before)
    if a.extra:
        # Joined AFTER the filter and BEFORE the permutation, so the fold assignment below
        # is bit-identical to the P37 run: the filter does not look at the extra column and
        # the permutation depends only on the surviving mp_id list. That identity is what
        # "reuse the same split" means.
        ex = pd.read_parquet(a.extra)
        add = [c for c in ex.columns if c not in ("mp_id",) and c not in df.columns]
        df = df.merge(ex[["mp_id"] + add], on="mp_id", how="left")
        logger.info("  joined %s -> columns %s", a.extra.name, add)

    logger.info("loading phonopy primitive cells (workers=%d) ...", a.workers)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        got = [r for r in ex.map(primitive_crystal, df.mp_id.tolist(), chunksize=8) if r]
    cry = {r["mp_id"]: r["crystal"] for r in got}
    df = df[df.mp_id.isin(cry)].reset_index(drop=True)
    logger.info("  crystals built: %d", len(cry))

    # the primitive N must agree with the descriptor's n_prim -- assert, do not hope
    bad = [m for m in df.mp_id if cry[m]["num_atoms"] != int(df.loc[df.mp_id == m, "n_prim"].iloc[0])]
    assert not bad, f"N mismatch on {len(bad)} materials, e.g. {bad[:3]}"
    logger.info("  N(phonopy primitive) == n_prim for all %d materials", len(df))

    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(df.mp_id.to_numpy())
    fold_of = {m: i % NFOLD for i, m in enumerate(perm)}
    df["fold"] = df.mp_id.map(fold_of)

    extra = [x for x in a.match_strata.split(",") if x.strip()]
    if extra:
        from ase.data import atomic_masses
        import phonopy as _ph  # noqa: F401  (cry already carries what we need)
        mm, vv = [], []
        for m in df.mp_id:
            c_ = cry[m]
            mm.append(float(np.mean([atomic_masses[int(t)] for t in c_["atom_types"]])))
            la, lb, lc = [float(x) for x in c_["lengths"]]
            al, be, ga = np.radians([float(x) for x in c_["angles"]])
            vv.append(la * lb * lc * np.sqrt(max(0.0, 1 - np.cos(al) ** 2 - np.cos(be) ** 2
                                                 - np.cos(ga) ** 2
                                                 + 2 * np.cos(al) * np.cos(be) * np.cos(ga)))
                      / max(int(c_["num_atoms"]), 1))
        df["_mass"] = mm
        df["_volpa"] = vv
        logger.info("  extra strata: %s", extra)


    prov = {"created_utc": datetime.now(timezone.utc).isoformat(),
            "split_unit": "material", "K_fold": NFOLD, "seed": a.seed,
            "min_N": MIN_N, "max_N": a.max_n or None, "tie_frac": a.tie_frac,
            "match_strata": extra,
            "structure_source": "phonopy primitive cell (NOT the phonix `structure` column; "
                                "that column is the conventional cell for some materials)",
            "n_materials": len(df), "columns": cols,
            "extra_labels": str(a.extra) if a.extra else None,
            "descriptors": {}}

    for c in cols:
        sub = df[df[c].notna()].copy()
        s = sub[c].to_numpy(dtype=float)
        sd = float(np.std(s)) or 1.0
        counts = []
        for k in range(NFOLD):
            g = sub[sub.fold == k]
            pairs = []
            group_keys = ["n_prim"]
            if extra:
                # Quartiles are computed WITHIN each N stratum, so the blocking is on the
                # same footing as the same-N constraint itself.
                for name, col in (("mass", "_mass"), ("volume", "_volpa")):
                    if name in extra:
                        q = g.groupby("n_prim")[col].transform(
                            lambda v: pd.qcut(v, 4, labels=False, duplicates="drop")
                            if v.nunique() >= 4 else 0)
                        g = g.assign(**{f"_q_{name}": q.fillna(0).astype(int)})
                        group_keys.append(f"_q_{name}")
            for keyv, grp in g.groupby(group_keys):
                n = keyv[0] if isinstance(keyv, tuple) else keyv
                idx = grp.index.to_numpy()
                if len(idx) < 2:
                    continue
                cap = min(MAX_PER_STRATUM, len(idx) * (len(idx) - 1) // 2)
                pick = rng.choice(idx, size=cap * 2, replace=True)
                for t in range(cap):
                    i, j = int(pick[2 * t]), int(pick[2 * t + 1])
                    if i == j:
                        continue
                    vi, vj = sub.at[i, c], sub.at[j, c]
                    if abs(vi - vj) / sd < a.tie_frac:        # near-tie removal
                        continue
                    # winner = larger value; direction is irrelevant to eta (a global
                    # flip leaves the error rate unchanged)
                    w, l = (i, j) if vi > vj else (j, i)
                    pairs.append({
                        "winner_crystal": cry[sub.at[w, "mp_id"]],
                        "loser_crystal": cry[sub.at[l, "mp_id"]],
                        "winner_score": {c: float(sub.at[w, c])},
                        "loser_score": {c: float(sub.at[l, c])},
                        "margin": float(abs(vi - vj)),
                        "property": c,
                        "stratum": int(n),
                        "stratum_range": f"N={int(n)}",
                        "mp_id_w": sub.at[w, "mp_id"], "mp_id_l": sub.at[l, "mp_id"],
                        "fold": k,
                    })
            torch.save({"pairs": pairs, "mode": "known", "property": c,
                        "contamination": {"flip_rate": 0.0, "n_flipped": 0}},
                       a.out / "folds" / f"fold{k}_phonon_{c}.pt")
            counts.append(len(pairs))
        prov["descriptors"][c] = {"n_materials": len(sub), "pairs_per_fold": counts,
                                  "pairs_total": int(sum(counts)), "score_sd": sd}
        logger.info("  %-13s materials=%4d  pairs/fold=%s  total=%d",
                    c, len(sub), counts, sum(counts))

    (a.out / "provenance.json").write_text(json.dumps(prov, indent=2))
    logger.info("\nwrote %s", a.out)


if __name__ == "__main__":
    main()
