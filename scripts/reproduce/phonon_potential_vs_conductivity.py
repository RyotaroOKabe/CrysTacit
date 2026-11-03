"""K2: does the learned preference
score f-hat (trained on omega_ac_max pairs, folds 0-3) preserve the ordering of the TRUE
kappa_L on the training corpus?

Three scores are compared on the same materials: (i) omega_ac_max itself, (ii) -f_hat
(f_hat is a cost: LOWER = preferred, so the sign is flipped once here), (iii) a
composition-only logistic model (100-dim element fractions, fitted out-of-fold on kappa_L
pairs). Quantities (pre-declared): Spearman rho with log10 kappa_L; pairwise accuracy over all
material pairs with |delta log10 kappa_L| >= 0.05 (near-tie rule as in klat_on_the_ladder.py);
95% CI by material-level bootstrap (1,000). Reported on all folds and on fold 4 only (the
f_hat hold-out).

    PYTHONNOUSERSITE=1 python scripts/k2_fhat_vs_kappa.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/2026-09-11_phonon_kappa_posthoc"
TIE = 0.05
ELEMS = 100


def elem_frac(formula):
    v = np.zeros(ELEMS)
    for el, amt in Composition(formula).get_el_amt_dict().items():
        z = Composition(el).elements[0].Z
        if z <= ELEMS:
            v[z - 1] = amt
    return v / max(v.sum(), 1e-9)


def pair_acc(score, y, rng=None, n_boot=0):
    """Pairwise accuracy of `score` against y over all pairs with |dy| >= TIE."""
    def acc(idx):
        s, t = score[idx], y[idx]
        ds = s[:, None] - s[None, :]; dt = t[:, None] - t[None, :]
        m = np.triu(np.abs(dt) >= TIE, 1)
        return float(((np.sign(ds) == np.sign(dt)) & m).sum() / m.sum())
    n = len(y); base = acc(np.arange(n))
    if not n_boot:
        return base, None
    boots = [acc(rng.choice(n, n)) for _ in range(n_boot)]
    return base, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def comp_score_oof(c):
    """Composition-only score for kappa ordering, fitted out-of-fold on within-fold pairs."""
    X = np.stack([elem_frac(f) for f in c["formula"]])
    y = c["log10_klat"].to_numpy(); fold = c["fold"].to_numpy()
    score = np.zeros(len(c))
    for k in range(5):
        tr = np.where(fold != k)[0]
        # pairwise difference features, label = sign(dy), tie-free
        rng = np.random.default_rng(k)
        i = rng.choice(tr, 20000); j = rng.choice(tr, 20000)
        keep = np.abs(y[i] - y[j]) >= TIE
        dX = X[i[keep]] - X[j[keep]]; lab = (y[i[keep]] > y[j[keep]]).astype(int)
        clf = LogisticRegression(max_iter=2000, C=1.0, fit_intercept=False).fit(dX, lab)
        te = np.where(fold == k)[0]
        score[te] = X[te] @ clf.coef_[0]
    return score


def main():
    global R
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=R)
    a = ap.parse_args()
    R = a.results
    rng = np.random.default_rng(0)
    c = pd.read_csv(R / "corpus.csv")
    f = pd.read_csv(R / "fhat_corpus.csv")
    f["mp_id"] = [Path(p).stem for p in f["cif"]]
    c = c.merge(f[["mp_id", "f_hat"]], on="mp_id", how="inner")
    c = c[c["has_klat"] & np.isfinite(c["f_hat"])].reset_index(drop=True)
    c["neg_f_hat"] = -c["f_hat"]
    c["comp_score"] = comp_score_oof(c)
    out = dict(n=int(len(c)), tie_log10=TIE,
               sign_note="f_hat is a cost (lower = preferred); -f_hat is used as the score", subsets={})
    for name, sub in (("all_folds", c), ("fold4_holdout", c[c["fold"] == 4])):
        y = sub["log10_klat"].to_numpy(); res = {}
        for lab, col in (("omega_ac_max", "omega_ac_max"), ("neg_f_hat", "neg_f_hat"), ("composition_only", "comp_score")):
            s = sub[col].to_numpy(float)
            rho = float(spearmanr(s, y).correlation)
            acc, ci = pair_acc(s, y, rng, n_boot=1000 if len(sub) <= 600 else 300)
            res[lab] = dict(spearman_vs_log10_klat=rho, pairwise_acc=acc, pairwise_acc_ci95=ci)
        # how well -f_hat reproduces omega itself (its own training target), for reference
        res["neg_f_hat_vs_omega"] = dict(spearman=float(spearmanr(sub["neg_f_hat"], sub["omega_ac_max"]).correlation),
                                         pairwise_acc=pair_acc(sub["neg_f_hat"].to_numpy(float), sub["omega_ac_max"].to_numpy(float))[0])
        out["subsets"][name] = dict(n=int(len(sub)), **res)
    c[["mp_id", "fold", "formula", "log10_klat", "omega_ac_max", "f_hat", "neg_f_hat", "comp_score", "mean_mass", "vpa", "natoms_prim"]].to_csv(R / "k2_scores.csv", index=False)
    (R / "k2_fhat_vs_kappa.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["subsets"], indent=1))


if __name__ == "__main__":
    sys.exit(main())
