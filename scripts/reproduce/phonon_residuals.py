"""K5-D: what the proxy misses.

On the corpus: log10 kappa_L ~ omega_ac_max (single regression) -> residual r. Compare the
bottom 5% (omega high, kappa low) and top 5% of r on natoms_prim, mean_mass, modulus, mfp,
crystal system; Spearman(log10 kappa_L, omega_ac_max) stratified by natoms_prim (<=4 / 5-8 / 9-20).

    PYTHONNOUSERSITE=1 python scripts/k5_residuals.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/2026-09-11_phonon_kappa_posthoc"
CORE = ROOT / "data/phonon/phonix/phonix_core.parquet"
SYS = [(1, 2, "triclinic"), (3, 15, "monoclinic"), (16, 74, "orthorhombic"), (75, 142, "tetragonal"),
       (143, 167, "trigonal"), (168, 194, "hexagonal"), (195, 230, "cubic")]


def crystal_system(spg):
    for lo, hi, nm in SYS:
        if lo <= spg <= hi:
            return nm
    return "?"


def main():
    global R, CORE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=R)
    ap.add_argument("--core", type=Path, default=CORE)
    a = ap.parse_args()
    R = a.results
    CORE = a.core
    c = pd.read_csv(R / "corpus.csv")
    c = c[c["has_klat"]].reset_index(drop=True)
    core = pd.read_parquet(CORE, columns=["mp_id", "modulus[GPa]", "mfp[nm]", "volume[A^3]", "natoms_prim"]).rename(
        columns={"modulus[GPa]": "modulus", "mfp[nm]": "mfp"})
    for col in ("modulus", "mfp"):
        core[col] = pd.to_numeric(core[col], errors="coerce")
    c = c.merge(core[["mp_id", "modulus", "mfp"]], on="mp_id", how="left")
    x, y = c["omega_ac_max"].to_numpy(), c["log10_klat"].to_numpy()
    a, b = np.polyfit(x, y, 1)
    c["resid"] = y - (a * x + b)
    c["system"] = [crystal_system(int(s)) for s in c["spg_number"]]
    lo, hi = np.percentile(c["resid"], 5), np.percentile(c["resid"], 95)
    bot, top = c[c["resid"] <= lo], c[c["resid"] >= hi]

    def summ(d):
        return dict(n=int(len(d)), natoms_prim_median=float(d["natoms_prim"].median()), mean_mass_median=float(d["mean_mass"].median()),
                    vpa_median=float(d["vpa"].median()), modulus_median=float(d["modulus"].median()), mfp_median=float(d["mfp"].median()),
                    omega_median=float(d["omega_ac_max"].median()), log10_klat_median=float(d["log10_klat"].median()),
                    systems=d["system"].value_counts().head(3).to_dict(),
                    examples=[dict(formula=r.formula, mp_id=r.mp_id, omega=round(r.omega_ac_max, 2), klat=round(10 ** r.log10_klat, 2),
                                   n=int(r.natoms_prim), mass=round(r.mean_mass, 1)) for r in d.sort_values("resid").head(5).itertuples()]
                    if d is bot else
                    [dict(formula=r.formula, mp_id=r.mp_id, omega=round(r.omega_ac_max, 2), klat=round(10 ** r.log10_klat, 2),
                          n=int(r.natoms_prim), mass=round(r.mean_mass, 1)) for r in d.sort_values("resid", ascending=False).head(5).itertuples()])
    strata = {}
    for nm, (l, h) in (("N<=4", (1, 4)), ("N5-8", (5, 8)), ("N9-20", (9, 20))):
        d = c[(c["natoms_prim"] >= l) & (c["natoms_prim"] <= h)]
        strata[nm] = dict(n=int(len(d)), spearman=float(spearmanr(d["omega_ac_max"], d["log10_klat"]).correlation),
                          r2_single=float(np.corrcoef(d["omega_ac_max"], d["log10_klat"])[0, 1] ** 2))
    out = dict(n=int(len(c)),
               fit=dict(slope=float(a), intercept=float(b), spearman_all=float(spearmanr(x, y).correlation), r2=float(np.corrcoef(x, y)[0, 1] ** 2)),
               residual_sd=float(c["resid"].std()), bottom5=summ(bot), top5=summ(top), by_natoms=strata,
               spearman_resid_vs=dict(natoms_prim=float(spearmanr(c["resid"], c["natoms_prim"]).correlation),
                                      mean_mass=float(spearmanr(c["resid"], c["mean_mass"]).correlation),
                                      modulus=float(spearmanr(c["resid"], c["modulus"], nan_policy="omit").correlation),
                                      mfp=float(spearmanr(c["resid"], c["mfp"], nan_policy="omit").correlation)))
    c.to_csv(R / "k5_corpus_resid.csv", index=False)
    (R / "k5_residuals.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
