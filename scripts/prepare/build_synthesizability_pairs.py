"""J0: build the provenance preference pairs for the ICSD-as-judge demo.

Type  : one-time (task-specific), zero-cost (local files only, no API calls).

Inputs (all pre-existing, read-only; identical to the pilot's stage A):
  results/2026-09-08_synth_llm/mp20_nprim.parquet      material_id, pretty_formula,
                                                        e_above_hull, sg_number, n_prim, anon_gcd
  results/2026-09-08_synth_llm/mp_provenance.jsonl     keyed by material_id (theoretical, database_IDs)
  results/2026-09-08_synth_llm/layers_v2/pairs_A.json  the pilot's S4p 690 pairs (reconciliation only)
  data/pretrain/mp_20/{train,val,test}.csv             raw `cif` column

Frozen rules implemented here (do not change after the run):
  * population 4 <= n_prim <= 20; buckets exp / unrep / ambiguous exactly as
    build_mp_pairs.py (ambiguous never used).
  * S4' = (pretty_formula, n_prim) exp-vs-unrep pairs, ALL of them, test only.
    Their compositions are removed from every S1 pool.
  * S1 composition holdout: sha256("42:" + formula)[:8] / 2**64 < 0.8 -> TRAIN.
  * S1 pairs: 1-1 random matching within n_prim (seed 42), each material used
    once across S4' -> S1 TEST -> S1 TRAIN (in that order).
  * S2 (report-only): built from S1 TEST materials, grouping (anon_gcd, n_prim);
    reuse of TEST materials is allowed because nothing is trained on them.
  * cross-fit: S1 TRAIN compositions -> 5 folds via sha256("42:fold:" + formula);
    pairs are matched WITHIN (fold, n_prim) so both compositions of a held-out
    pair are unseen by the model trained on the other four folds.
  * structures: mp_20 cif -> spglib primitive (symprec 0.01) -> structure_to_crystal.

Outputs (<out> is passed as an argument; refuses to overwrite):
  <out>/pairs/{train_S1,test_S1,test_S4p,test_S2,smoke_200}.pt
  <out>/folds/{train_ex,held}{0..4}.pt
  <out>/pairs_manifest.json   counts, seed, sha256 of every .pt, reconciliation result
  <out>/pair_tables/*.jsonl    one row per pair with ids / formulas / e_hull / sg (for J4)
"""
# ruff: noqa: E402  (thread caps must precede the numpy import)
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import logging
import random
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PILOT_DIR = Path("results/2026-09-08_synth_llm")
MP20_PARQUET = PILOT_DIR / "mp20_nprim.parquet"
PROVENANCE_JSONL = PILOT_DIR / "mp_provenance.jsonl"
PILOT_PAIRS_JSON = PILOT_DIR / "layers_v2" / "pairs_A.json"
CSV_DIR = Path("data/pretrain/mp_20")
CSV_FILES = ["train.csv", "val.csv", "test.csv"]

MIN_N, MAX_N = 4, 20
PRIM_SYMPREC = 0.01
N_FOLDS = 5
PROPERTY = "provenance"


# ---------------------------------------------------------------------------
# frozen label / split / fold rules
# ---------------------------------------------------------------------------

def has_icsd(database_ids) -> bool:
    return isinstance(database_ids, dict) and bool(database_ids.get("icsd"))


def assign_bucket(theoretical, database_ids) -> str:
    if theoretical is False:
        return "exp"
    if theoretical is True:
        return "ambiguous" if has_icsd(database_ids) else "unrep"
    return "unknown"


def hash_frac(s: str) -> float:
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_of(formula: str, seed: int, train_frac: float) -> str:
    return "TRAIN" if hash_frac(f"{seed}:{formula}") < train_frac else "TEST"


def fold_of(formula: str, seed: int, n_folds: int) -> int:
    h = hashlib.sha256(f"{seed}:fold:{formula}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") % n_folds


def sub_seed(seed: int, *parts) -> int:
    s = ":".join([str(seed)] + [str(p) for p in parts])
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


# ---------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------

def match_within_groups(df: pd.DataFrame, group_cols: list[str], rng: random.Random) -> list[dict]:
    """1-1 seeded random exp<->unrep matching inside each group (same scheme
    as build_mp_pairs.py / s0b2_pool_mp.py)."""
    out = []
    for key, g in df.groupby(group_cols, sort=True):
        exp_ids = sorted(g.loc[g["bucket"] == "exp", "material_id"])
        unrep_ids = sorted(g.loc[g["bucket"] == "unrep", "material_id"])
        if not exp_ids or not unrep_ids:
            continue
        rng.shuffle(exp_ids)
        rng.shuffle(unrep_ids)
        for i in range(min(len(exp_ids), len(unrep_ids))):
            out.append({"material_id_exp": exp_ids[i], "material_id_unrep": unrep_ids[i],
                        "n_prim": int(g["n_prim"].iloc[0])})
    return sorted(out, key=lambda c: (c["n_prim"], c["material_id_exp"], c["material_id_unrep"]))


def pair_row(c: dict, lookup: dict, layer: str, split: str, fold=None) -> dict:
    e, u = lookup[c["material_id_exp"]], lookup[c["material_id_unrep"]]
    return {
        "material_id_win": e["material_id"], "material_id_los": u["material_id"],
        "formula_win": e["pretty_formula"], "formula_los": u["pretty_formula"],
        "n_prim": int(e["n_prim"]),
        "e_hull_win": float(e["e_above_hull"]), "e_hull_los": float(u["e_above_hull"]),
        "sg_win": int(e["sg_number"]), "sg_los": int(u["sg_number"]),
        "anon_win": e["anon_gcd"], "anon_los": u["anon_gcd"],
        "layer": layer, "split": split, "fold": fold,
    }


# ---------------------------------------------------------------------------
# structures
# ---------------------------------------------------------------------------

def load_needed_cifs(needed: set) -> dict:
    raw = {}
    for name in CSV_FILES:
        df = pd.read_csv(CSV_DIR / name, usecols=["material_id", "cif"])
        df = df[df["material_id"].isin(needed)]
        raw.update(dict(zip(df["material_id"], df["cif"])))
    return raw


def _cif_to_crystal(item):
    """Worker: raw cif -> primitive (spglib, symprec 0.01) -> crystal dict.
    Returns (material_id, crystal | None, n_atoms)."""
    mid, cif = item
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from dpo.utils.structure_utils import structure_to_crystal
    try:
        s = Structure.from_str(cif, fmt="cif")
        try:
            s = SpacegroupAnalyzer(s, symprec=PRIM_SYMPREC).find_primitive() or s
        except Exception:  # noqa: BLE001
            pass
        return mid, structure_to_crystal(s), len(s)
    except Exception:  # noqa: BLE001
        return mid, None, -1


def build_crystals(raw: dict, workers: int) -> tuple[dict, list]:
    items = sorted(raw.items())
    crystals, failed = {}, []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for mid, cry, _n in ex.map(_cif_to_crystal, items, chunksize=64):
            if cry is None:
                failed.append(mid)
            else:
                crystals[mid] = cry
    return crystals, failed


def to_pt(rows: list[dict], crystals: dict) -> dict:
    pairs = []
    for r in rows:
        pairs.append({
            "winner_crystal": crystals[r["material_id_win"]],
            "loser_crystal": crystals[r["material_id_los"]],
            "winner_score": 1.0, "loser_score": 0.0, "margin": 1.0,
            "property": PROPERTY, "stratum": r["n_prim"], "stratum_range": None,
            **{k: r[k] for k in ("material_id_win", "material_id_los", "formula_win",
                                 "formula_los", "layer", "split", "fold")},
        })
    return {"mode": "denovo", "property": PROPERTY, "pairs": pairs}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--smoke-n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-materials", type=int, default=None,
                    help="DRY-RUN ONLY: keep the first K eligible materials (by id) to exercise the code path")
    a = ap.parse_args()

    import torch

    out = a.out
    if out.exists() and any(out.iterdir()):
        logger.error("output dir exists and is non-empty, refusing: %s", out.resolve())
        sys.exit(3)
    for sub in ("pairs", "folds", "pair_tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    logger.info("output dir: %s", out.resolve())
    random.seed(a.seed)
    np.random.seed(a.seed)

    # ---- A. load, join, bucket ----
    mp20 = pd.read_parquet(MP20_PARQUET, columns=[
        "material_id", "pretty_formula", "e_above_hull", "sg_number", "n_prim", "anon_gcd"])
    prov_rows = [json.loads(line) for line in open(PROVENANCE_JSONL) if line.strip()]
    prov = pd.DataFrame(prov_rows)[["material_id", "theoretical", "database_IDs"]]
    joined = mp20.merge(prov, on="material_id", how="inner", validate="one_to_one")
    pop = joined[(joined["n_prim"] >= MIN_N) & (joined["n_prim"] <= MAX_N)].copy()
    pop["bucket"] = [assign_bucket(t, d) for t, d in zip(pop["theoretical"], pop["database_IDs"])]
    counts = pop["bucket"].value_counts().to_dict()
    n_no_prov = int(((mp20["n_prim"] >= MIN_N) & (mp20["n_prim"] <= MAX_N)).sum()) - len(pop)
    logger.info("population: %d in window; buckets %s; no provenance %d", len(pop), counts, n_no_prov)
    elig = pop[pop["bucket"].isin(["exp", "unrep"])].copy()
    elig = elig.dropna(subset=["e_above_hull", "sg_number"])
    if a.limit_materials:
        elig = elig.sort_values("material_id").head(a.limit_materials)
        logger.warning("DRY RUN: limited to %d materials", len(elig))
    lookup = elig.set_index("material_id", drop=False).to_dict(orient="index")

    # ---- B. S4' first: the pilot's 690 polymorph pairs VERBATIM, test only ----
    # Why verbatim and not re-matched: inside an unbalanced (formula, N) group the
    # 1-1 matching picks a random subset of the larger side, so a re-match with a
    # different RNG stream reproduces the counts but not the material ids
    # (measured 2026-09-10, job 58185104: 558/690 identical). The pilot's 690 are
    # the pairs the baseline values (0.696 / 0.633) were measured on, so
    # they are taken as-is; a fresh match is used only in the dry run.
    recon = {"pilot_file": str(PILOT_PAIRS_JSON), "checked": False}
    if PILOT_PAIRS_JSON.exists() and not a.limit_materials:
        pil = json.loads(PILOT_PAIRS_JSON.read_text())
        pil_pairs = []
        for ss in ("TRAIN", "HOLD"):
            pil_pairs += pil["layers"]["S4p"][ss]["pairs"]
        missing = [m for p in pil_pairs for m in (p["material_id_exp"], p["material_id_unrep"]) if m not in lookup]
        if missing:
            logger.error("pilot S4p materials not in the eligible pool: %d (e.g. %s) -- ABORT",
                         len(missing), missing[:5])
            sys.exit(4)
        s4p = []
        for p in pil_pairs:
            e, u = lookup[p["material_id_exp"]], lookup[p["material_id_unrep"]]
            assert e["bucket"] == "exp" and u["bucket"] == "unrep", p["pair_uid"]
            assert e["pretty_formula"] == u["pretty_formula"] and int(e["n_prim"]) == int(u["n_prim"]), p["pair_uid"]
            s4p.append({"material_id_exp": e["material_id"], "material_id_unrep": u["material_id"],
                        "n_prim": int(e["n_prim"])})
        s4p = sorted(s4p, key=lambda c: (c["n_prim"], c["material_id_exp"], c["material_id_unrep"]))
        recon = {"pilot_file": str(PILOT_PAIRS_JSON), "checked": True, "n_pilot": len(pil_pairs),
                 "n_used_verbatim": len(s4p), "note": "S4' pairs are the pilot's pairs verbatim"}
        logger.info("S4' taken verbatim from the pilot: %s", recon)
    else:
        rng = random.Random(sub_seed(a.seed, "S4p", "match"))
        s4p = match_within_groups(elig, ["pretty_formula", "n_prim"], rng)
    s4p_formulas = {lookup[c["material_id_exp"]]["pretty_formula"] for c in s4p}
    used = set()
    for c in s4p:
        used.update((c["material_id_exp"], c["material_id_unrep"]))
    logger.info("S4': %d pairs from %d compositions", len(s4p), len(s4p_formulas))

    # ---- C. S1 pools: exclude S4' compositions, composition holdout ----
    s1_pool = elig[~elig["pretty_formula"].isin(s4p_formulas) & ~elig["material_id"].isin(used)].copy()
    s1_pool["split"] = [split_of(f, a.seed, a.train_frac) for f in s1_pool["pretty_formula"]]
    # any composition still present in both splits would be a bug of the hash split
    both = set(s1_pool.loc[s1_pool.split == "TRAIN", "pretty_formula"]) & \
        set(s1_pool.loc[s1_pool.split == "TEST", "pretty_formula"])
    assert not both, f"composition leak across split: {len(both)}"

    rows = {}
    # S1 TEST before S1 TRAIN (scarce side first)
    test_pool = s1_pool[s1_pool.split == "TEST"]
    rng = random.Random(sub_seed(a.seed, "S1", "TEST", "match"))
    s1_test = match_within_groups(test_pool, ["n_prim"], rng)
    rows["test_S1"] = [pair_row(c, lookup, "S1", "TEST") for c in s1_test]
    for c in s1_test:
        used.update((c["material_id_exp"], c["material_id_unrep"]))

    train_pool = s1_pool[(s1_pool.split == "TRAIN") & ~s1_pool["material_id"].isin(used)]
    rng = random.Random(sub_seed(a.seed, "S1", "TRAIN", "match"))
    s1_train = match_within_groups(train_pool, ["n_prim"], rng)
    rows["train_S1"] = [pair_row(c, lookup, "S1", "TRAIN") for c in s1_train]
    for c in s1_train:
        used.update((c["material_id_exp"], c["material_id_unrep"]))

    # S2 report-only, from S1 TEST materials (reuse allowed: test only)
    rng = random.Random(sub_seed(a.seed, "S2", "TEST", "match"))
    s2 = match_within_groups(test_pool, ["anon_gcd", "n_prim"], rng)
    rows["test_S2"] = [pair_row(c, lookup, "S2", "TEST") for c in s2]
    rows["test_S4p"] = [pair_row(c, lookup, "S4p", "TEST") for c in s4p]

    # ---- D. cross-fit folds inside S1 TRAIN materials: fold by composition, match within (fold, N) ----
    tp = s1_pool[s1_pool.split == "TRAIN"].copy()
    tp["fold"] = [fold_of(f, a.seed, a.folds) for f in tp["pretty_formula"]]
    fold_rows = {k: [] for k in range(a.folds)}
    for k in range(a.folds):
        rng = random.Random(sub_seed(a.seed, "fold", k, "match"))
        cands = match_within_groups(tp[tp.fold == k], ["n_prim"], rng)
        fold_rows[k] = [pair_row(c, lookup, "S1", "CF", fold=k) for c in cands]
    for k in range(a.folds):
        f_formulas = {r[key] for r in fold_rows[k] for key in ("formula_win", "formula_los")}
        o_formulas = {r[key] for j in range(a.folds) if j != k for r in fold_rows[j]
                      for key in ("formula_win", "formula_los")}
        assert not (f_formulas & o_formulas), f"fold {k} composition leak"

    for name, rs in rows.items():
        logger.info("%-9s %6d pairs", name, len(rs))
    for k in range(a.folds):
        logger.info("fold %d   %6d pairs", k, len(fold_rows[k]))

    # material-reuse invariant (S2 excluded: it reuses TEST materials by design)
    seen, viol = set(), 0
    for name in ("test_S4p", "test_S1", "train_S1"):
        for r in rows[name]:
            for m in (r["material_id_win"], r["material_id_los"]):
                viol += m in seen
                seen.add(m)
    assert viol == 0, f"material reuse: {viol}"
    train_f = {r[k] for r in rows["train_S1"] for k in ("formula_win", "formula_los")}
    test_f = {r[k] for n in ("test_S1", "test_S4p", "test_S2") for r in rows[n]
              for k in ("formula_win", "formula_los")}
    assert not (train_f & test_f), "composition leak TRAIN vs TEST"

    # ---- E. structures ----
    needed = set()
    for rs in list(rows.values()) + list(fold_rows.values()):
        for r in rs:
            needed.update((r["material_id_win"], r["material_id_los"]))
    logger.info("building crystal dicts for %d materials (%d workers) ...", len(needed), a.workers)
    raw = load_needed_cifs(needed)
    crystals, failed = build_crystals(raw, a.workers)
    logger.info("crystals: %d ok, %d failed/missing", len(crystals), len(failed) + len(needed - set(raw)))
    n_mismatch = sum(1 for m, c in crystals.items() if c["num_atoms"] != int(lookup[m]["n_prim"]))
    logger.info("num_atoms != recorded n_prim: %d (kept; N used for pairing is the parquet n_prim)", n_mismatch)

    def keep(rs):
        return [r for r in rs if r["material_id_win"] in crystals and r["material_id_los"] in crystals]

    dropped = {}
    for name in rows:
        n0 = len(rows[name])
        rows[name] = keep(rows[name])
        dropped[name] = n0 - len(rows[name])
    for k in fold_rows:
        n0 = len(fold_rows[k])
        fold_rows[k] = keep(fold_rows[k])
        dropped[f"fold{k}"] = n0 - len(fold_rows[k])

    # ---- F. write ----
    written = {}
    for name, rs in rows.items():
        p = out / "pairs" / f"{name}.pt"
        torch.save(to_pt(rs, crystals), p)
        written[str(p)] = {"n_pairs": len(rs), "sha256": sha256_file(p)}
        with open(out / "pair_tables" / f"{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
    rng = random.Random(sub_seed(a.seed, "smoke"))
    smoke = rng.sample(rows["train_S1"], min(a.smoke_n, len(rows["train_S1"])))
    p = out / "pairs" / f"smoke_{a.smoke_n}.pt"
    torch.save(to_pt(smoke, crystals), p)
    written[str(p)] = {"n_pairs": len(smoke), "sha256": sha256_file(p)}
    for k in range(a.folds):
        held = fold_rows[k]
        train_ex = [r for j in range(a.folds) if j != k for r in fold_rows[j]]
        for tag, rs in (("held", held), ("train_ex", train_ex)):
            p = out / "folds" / f"{tag}{k}.pt"
            torch.save(to_pt(rs, crystals), p)
            written[str(p)] = {"n_pairs": len(rs), "sha256": sha256_file(p)}
        with open(out / "pair_tables" / f"held{k}.jsonl", "w") as f:
            for r in held:
                f.write(json.dumps(r) + "\n")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/prepare/build_synthesizability_pairs.py",
        "seed": a.seed, "train_frac": a.train_frac, "n_folds": a.folds,
        "dry_run_limit_materials": a.limit_materials,
        "population": {"n_in_window": int(len(pop)), "buckets": {k: int(v) for k, v in counts.items()},
                       "n_no_provenance": n_no_prov, "n_eligible": int(len(elig))},
        "s4p": {"n_pairs": len(rows["test_S4p"]), "n_compositions": len(s4p_formulas),
                "reconciliation": recon},
        "s1": {"n_materials_train": int((s1_pool.split == "TRAIN").sum()),
               "n_materials_test": int((s1_pool.split == "TEST").sum()),
               "n_pairs_train": len(rows["train_S1"]), "n_pairs_test": len(rows["test_S1"])},
        "s2_test": {"n_pairs": len(rows["test_S2"])},
        "folds": {k: len(fold_rows[k]) for k in range(a.folds)},
        "crystals": {"n_needed": len(needed), "n_ok": len(crystals), "n_failed": len(failed),
                     "n_num_atoms_mismatch": n_mismatch, "symprec": PRIM_SYMPREC},
        "dropped_for_missing_structure": dropped,
        "files": written,
        "pt_schema": "pairs[i] = {winner_crystal, loser_crystal (structure_to_crystal dicts), "
                     "winner_score 1.0, loser_score 0.0, margin 1.0 (placeholders, unused by "
                     "dpo.potential.train), property, stratum=n_prim, material_id_win/los, "
                     "formula_win/los, layer, split, fold}. score.py margins[i] <-> pairs[i].",
    }
    (out / "pairs_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("wrote %s", (out / "pairs_manifest.json").resolve())


if __name__ == "__main__":
    main()
