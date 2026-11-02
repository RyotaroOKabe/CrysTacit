"""J4: frozen evaluation of the ICSD-as-judge demo.

Type  : one-time (task-specific). CPU only. No API calls.

Everything below implements the PRE-REGISTERED formulas verbatim; nothing is
tuned after seeing the margins. If an analysis was not registered it is
not computed here (post-hoc analyses go in a separate script and are labelled).

Scoring convention: each pair i gets s_i in {0, 0.5, 1}
  s = 1 if the scorer prefers the exp member, 0.5 on a tie, 0 otherwise.
  f-hat  : d_i = f(loser) - f(winner) from dpo.potential.score (margins[i] <-> pairs[i]);
           d > 0 -> 1, d == 0 -> 0.5, d < 0 -> 0.
  comp   : 103-dim fractional composition difference v(A) - v(B), logistic regression
           fit on the S1 TRAIN pairs (A/B orientation randomized, seed 42, identical
           procedure on TRAIN and TEST), scored on the held-out pairs.
  e_hull : mp_20 e_above_hull, lower side = exp; tie -> 0.5.
  sym    : mp_20 sg_number, higher side = exp; tie -> 0.5.
  geo14  : 14 geometric descriptors (s0d_eta.py FEATURE_NAMES) from the primitive
           structure, logistic regression, 5-fold composition cross-fit INSIDE the
           evaluated set (report-only).

Paired difference: D_i = s_i(f-hat) - s_i(baseline);  Delta = mean(D);
  SE_Delta = sqrt((mean(D^2) - Delta^2) / n);  CI95 = Delta +/- 1.96 SE.
Wilson 95% CI on any accuracy p = mean(s): centre (p + z^2/2n)/(1 + z^2/n),
  half-width z*sqrt(p(1-p)/n + z^2/4n^2)/(1 + z^2/n), z = 1.96.
Branches: A if CI_low > 0, C if CI_high < 0, else B.

Usage:
  python scripts/evaluate_frozen.py --demo-dir <results dir> \
      --margins-main <dir with margins_test_{S1,S4p,S2}.pt> --margins-cf <dir with margins_fold{0..4}.pt> \
      --out <results dir>/eval.json [--extra-seed-dir <dir> ...]
"""
# ruff: noqa: E402  (thread caps must precede the numpy import)
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import logging
import random
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

Z = 1.96
N_ELEMENTS = 103
SEED = 42
N_FOLDS = 5
GEO_FEATURES = ["n_sites", "volume", "vol_per_atom", "density",
                "a_min", "a_mid", "a_max", "ang_min", "ang_mid", "ang_max",
                "d_min", "d_mean_nn", "sg_number", "is_p1"]


# ---------------------------------------------------------------------------
# statistics (frozen)
# ---------------------------------------------------------------------------

def wilson(s: np.ndarray) -> dict:
    n = len(s)
    p = float(s.mean())
    denom = 1 + Z**2 / n
    centre = (p + Z**2 / (2 * n)) / denom
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / denom
    return {"n": n, "acc": p, "ci_low": float(centre - half), "ci_high": float(centre + half),
            "n_ties": int((s == 0.5).sum())}


def paired_delta(s_model: np.ndarray, s_base: np.ndarray) -> dict:
    D = s_model - s_base
    n = len(D)
    delta = float(D.mean())
    var = float((D**2).mean() - delta**2)
    se = float(np.sqrt(max(var, 0.0) / n))
    lo, hi = delta - Z * se, delta + Z * se
    branch = "A" if lo > 0 else ("C" if hi < 0 else "B")
    b = int(((s_model == 1) & (s_base == 0)).sum())
    c = int(((s_model == 0) & (s_base == 1)).sum())
    return {"n": n, "delta": delta, "se": se, "ci_low": float(lo), "ci_high": float(hi),
            "branch": branch, "b_model_only": b, "c_base_only": c,
            "n_discordant_frac": float((D != 0).mean())}


def sign_score(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, 1.0, np.where(x < 0, 0.0, 0.5))


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------

def formula_vector(formula: str) -> np.ndarray:
    from pymatgen.core import Composition
    v = np.zeros(N_ELEMENTS)
    comp = Composition(formula)
    tot = comp.num_atoms
    for el, amt in comp.items():
        if 1 <= el.Z <= N_ELEMENTS:
            v[el.Z - 1] = amt / tot
    return v


def comp_features(rows: list[dict], rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Orientation-randomized pair features: X = v(A) - v(B), y = 1 iff A is exp."""
    X, y = [], []
    for r in rows:
        vw, vl = formula_vector(r["formula_win"]), formula_vector(r["formula_los"])
        if rng.random() < 0.5:
            X.append(vw - vl)
            y.append(1)
        else:
            X.append(vl - vw)
            y.append(0)
    return np.stack(X), np.array(y)


def fit_logistic(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=5000).fit(sc.transform(X), y)
    return sc, clf


def logistic_pair_scores(sc, clf, X, y) -> np.ndarray:
    """s_i = 1 if the classifier puts the exp member first (P(A is exp) on the
    correct side of 0.5), 0.5 at exactly 0.5."""
    p = clf.predict_proba(sc.transform(X))[:, 1]
    pred_exp_is_A = np.where(p > 0.5, 1, np.where(p < 0.5, 0, -1))
    s = np.where(pred_exp_is_A == -1, 0.5, (pred_exp_is_A == y).astype(float))
    return s


def rule_scores(rows: list[dict]) -> dict:
    eh = np.array([r["e_hull_los"] - r["e_hull_win"] for r in rows])   # >0: exp lower
    sg = np.array([r["sg_win"] - r["sg_los"] for r in rows])           # >0: exp higher
    return {"e_hull": sign_score(eh), "sym": sign_score(sg)}


def geo_features_of(crystal: dict) -> np.ndarray:
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    lat = Lattice.from_parameters(*crystal["lengths"], *crystal["angles"])
    s = Structure(lat, [int(z) for z in crystal["atom_types"]], crystal["frac_coords"])
    n = len(s)
    abc, ang = sorted(lat.abc), sorted(lat.angles)
    try:
        dm = s.distance_matrix
        iu = np.triu_indices(n, k=1)
        d_min = float(dm[iu].min()) if n > 1 else 0.0
        np.fill_diagonal(dm, np.inf)
        d_mean_nn = float(dm.min(axis=1).mean()) if n > 1 else 0.0
    except Exception:  # noqa: BLE001
        d_min = d_mean_nn = 0.0
    try:
        sg = float(SpacegroupAnalyzer(s, symprec=0.01).get_space_group_number())
    except Exception:  # noqa: BLE001
        sg = 1.0
    return np.array([n, lat.volume, lat.volume / n, float(s.density), *abc, *ang,
                     d_min, d_mean_nn, sg, 1.0 if sg == 1 else 0.0], dtype=float)


def fold_of(formula: str, seed: int, n_folds: int) -> int:
    h = hashlib.sha256(f"{seed}:fold:{formula}".encode()).digest()
    return int.from_bytes(h[:8], "big") % n_folds


def geo14_crossfit_scores(pairs: list[dict], rng: random.Random) -> np.ndarray:
    """Report-only: 5-fold composition cross-fit of the 14-feature logistic
    inside the evaluated set (same recipe as pilot s0d_eta.py)."""
    feats = [(geo_features_of(p["winner_crystal"]), geo_features_of(p["loser_crystal"])) for p in pairs]
    X, y, fold = [], [], []
    for p, (fw, fl) in zip(pairs, feats):
        if rng.random() < 0.5:
            X.append(fw - fl)
            y.append(1)
        else:
            X.append(fl - fw)
            y.append(0)
        fold.append(fold_of(p["formula_win"], SEED, N_FOLDS))
    X, y, fold = np.stack(X), np.array(y), np.array(fold)
    s = np.full(len(y), 0.5)
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        if te.sum() == 0 or len(np.unique(y[tr])) < 2:
            continue
        sc, clf = fit_logistic(X[tr], y[tr])
        s[te] = logistic_pair_scores(sc, clf, X[te], y[te])
    return s


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------

def load_pairs(pt: Path):
    import torch
    return torch.load(pt, weights_only=False)["pairs"]


def load_margins(pt: Path) -> np.ndarray:
    import torch
    m = torch.load(pt, weights_only=False)
    return np.asarray(m["margins"], dtype=float)


def rows_of(pairs) -> list[dict]:
    return [{k: p[k] for k in ("material_id_win", "material_id_los", "formula_win", "formula_los",
                               "layer", "split", "fold", "stratum")} for p in pairs]


def attach_table(rows: list[dict], table_jsonl: Path) -> None:
    by_key = {}
    for line in open(table_jsonl):
        r = json.loads(line)
        by_key[(r["material_id_win"], r["material_id_los"])] = r
    for r in rows:
        t = by_key[(r["material_id_win"], r["material_id_los"])]
        r.update({k: t[k] for k in ("e_hull_win", "e_hull_los", "sg_win", "sg_los", "n_prim")})


def by_n(rows, s):
    out = {}
    for n in sorted({r["n_prim"] for r in rows}):
        m = np.array([r["n_prim"] == n for r in rows])
        out[int(n)] = {"n": int(m.sum()), "acc": float(s[m].mean())}
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-dir", type=Path, required=True, help="J0 output dir (pairs/, folds/, pair_tables/)")
    ap.add_argument("--margins-main", type=Path, required=True)
    ap.add_argument("--margins-cf", type=Path, required=True)
    ap.add_argument("--extra-seed-dir", type=Path, action="append", default=[],
                    help="margins dir of an extra seed (robustness only; not used for the judgment)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--skip-geo14", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    logger.info("out: %s", a.out.resolve())

    D = a.demo_dir
    sets = {}
    for name in ("train_S1", "test_S1", "test_S4p", "test_S2"):
        pairs = load_pairs(D / "pairs" / f"{name}.pt")
        rows = rows_of(pairs)
        attach_table(rows, D / "pair_tables" / f"{name}.jsonl")
        sets[name] = {"pairs": pairs, "rows": rows}
        logger.info("%-9s %d pairs", name, len(rows))

    # ---- composition-only baseline: fit on TRAIN, score on held-out sets ----
    rng = random.Random(a.seed)
    Xtr, ytr = comp_features(sets["train_S1"]["rows"], rng)
    sc, clf = fit_logistic(Xtr, ytr)
    comp_scores = {}
    for name in ("test_S1", "test_S4p", "test_S2"):
        Xte, yte = comp_features(sets[name]["rows"], rng)
        comp_scores[name] = logistic_pair_scores(sc, clf, Xte, yte)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/evaluate/synthesizability.py",
        "seed": a.seed,
        "conventions": {
            "score": "s_i in {0, 0.5, 1}; 1 = scorer prefers the exp member; ties 0.5",
            "fhat_sign": "d = f(loser) - f(winner); d > 0 -> exp preferred",
            "paired_delta": "Delta = mean(s_fhat - s_base); SE = sqrt((mean(D^2) - Delta^2)/n); CI = Delta +/- 1.96 SE",
            "wilson": "z = 1.96",
            "branches": "A: ci_low > 0; B: CI contains 0; C: ci_high < 0",
        },
        "primary_S1": None, "secondary_S4p": None, "eta_provenance": None,
        "report_only": {}, "extra_seeds": {},
    }

    # ---- (i) primary: S1 TEST ----
    rows = sets["test_S1"]["rows"]
    d1 = load_margins(a.margins_main / "margins_test_S1.pt")
    assert len(d1) == len(rows), "margins/pairs length mismatch (S1 TEST)"
    s_f = sign_score(d1)
    rules = rule_scores(rows)
    report["primary_S1"] = {
        "n": len(rows),
        "fhat": wilson(s_f),
        "composition_only": wilson(comp_scores["test_S1"]),
        "delta_fhat_minus_composition": paired_delta(s_f, comp_scores["test_S1"]),
        "e_hull_rule": wilson(rules["e_hull"]), "sym_rule": wilson(rules["sym"]),
        "diagnostics": {
            "acc_by_n": by_n(rows, s_f),
            "fhat_agrees_with_lower_ehull": float((s_f == rules["e_hull"]).mean()),
            "fhat_agrees_with_higher_sym": float((s_f == rules["sym"]).mean()),
        },
    }
    logger.info("PRIMARY S1: fhat %.4f [%.4f, %.4f]  comp %.4f  Delta %.4f [%.4f, %.4f] -> branch %s",
                report["primary_S1"]["fhat"]["acc"], report["primary_S1"]["fhat"]["ci_low"],
                report["primary_S1"]["fhat"]["ci_high"], report["primary_S1"]["composition_only"]["acc"],
                *(report["primary_S1"]["delta_fhat_minus_composition"][k]
                  for k in ("delta", "ci_low", "ci_high", "branch")))

    # ---- (ii) secondary: S4' ----
    rows = sets["test_S4p"]["rows"]
    d4 = load_margins(a.margins_main / "margins_test_S4p.pt")
    assert len(d4) == len(rows), "margins/pairs length mismatch (S4p)"
    s_f = sign_score(d4)
    rules = rule_scores(rows)
    sec = {
        "n": len(rows),
        "fhat": wilson(s_f),
        "e_hull_rule": wilson(rules["e_hull"]), "sym_rule": wilson(rules["sym"]),
        "composition_only": wilson(comp_scores["test_S4p"]),
        "delta_fhat_minus_ehull": paired_delta(s_f, rules["e_hull"]),
        "delta_fhat_minus_sym_report_only": paired_delta(s_f, rules["sym"]),
        "diagnostics": {
            "acc_by_n": by_n(rows, s_f),
            "fhat_agrees_with_lower_ehull": float((s_f == rules["e_hull"]).mean()),
            "fhat_agrees_with_higher_sym": float((s_f == rules["sym"]).mean()),
        },
    }
    if not a.skip_geo14:
        sec["geo14_crossfit"] = wilson(geo14_crossfit_scores(sets["test_S4p"]["pairs"], random.Random(a.seed)))
    report["secondary_S4p"] = sec
    logger.info("SECONDARY S4p: fhat %.4f [%.4f, %.4f]  e_hull %.4f  sym %.4f  "
                "Delta %.4f [%.4f, %.4f] -> branch %s",
                sec["fhat"]["acc"], sec["fhat"]["ci_low"], sec["fhat"]["ci_high"],
                sec["e_hull_rule"]["acc"], sec["sym_rule"]["acc"],
                *(sec["delta_fhat_minus_ehull"][k] for k in ("delta", "ci_low", "ci_high", "branch")))

    # ---- (iii) eta_provenance: 5-fold cross-fit ----
    per_fold, s_all = [], []
    for k in range(N_FOLDS):
        pairs = load_pairs(D / "folds" / f"held{k}.pt")
        dk = load_margins(a.margins_cf / f"margins_fold{k}.pt")
        assert len(dk) == len(pairs), f"margins/pairs length mismatch (fold {k})"
        sk = sign_score(dk)
        per_fold.append({"fold": k, "n": len(sk), "acc": float(sk.mean()), "eta": float(1 - sk.mean())})
        s_all.append(sk)
    s_all = np.concatenate(s_all)
    report["eta_provenance"] = {"eta": float(1 - s_all.mean()), "accuracy_pooled": wilson(s_all),
                                "per_fold": per_fold, "in_sample": "not reported (locked section 2)"}
    logger.info("ETA: %.4f (pooled n=%d)", report["eta_provenance"]["eta"], len(s_all))

    # ---- (iv) report-only: S2 ----
    rows = sets["test_S2"]["rows"]
    d2 = load_margins(a.margins_main / "margins_test_S2.pt")
    assert len(d2) == len(rows), "margins/pairs length mismatch (S2)"
    s_f = sign_score(d2)
    report["report_only"]["S2"] = {
        "n": len(rows), "fhat": wilson(s_f), "composition_only": wilson(comp_scores["test_S2"]),
        "delta_fhat_minus_composition": paired_delta(s_f, comp_scores["test_S2"]),
        "acc_by_n": by_n(rows, s_f),
    }

    # ---- extra seeds (robustness only) ----
    for ed in a.extra_seed_dir:
        tag = ed.name
        rec = {}
        for name, key in (("test_S1", "S1"), ("test_S4p", "S4p")):
            p = ed / f"margins_{name}.pt"
            if p.exists():
                rec[key] = wilson(sign_score(load_margins(p)))
        report["extra_seeds"][tag] = rec

    a.out.write_text(json.dumps(report, indent=2, default=str))
    logger.info("wrote %s", a.out.resolve())


if __name__ == "__main__":
    main()
