"""Fig. S1: the flip-rate estimate with the exact and the surrogate margin, on the same benchmark.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402

SUR = REPO / "results/2026-08-04_eps_bias"
EXA = REPO / "results/2026-08-12_hddo_phaseA"
CONDS = ["flip00", "flip05", "flip10", "flip20"]
TRUTH = np.array([0.00, 0.05, 0.10, 0.20])
C = figstyle.COLORS


def load(root: Path, pattern: str):
    eps, lo, hi = [], [], []
    for c in CONDS:
        m = json.loads((root / pattern.format(c=c) / "flip_bayes_report.json").read_text())["stage4_marginalized"]
        eps.append(m["eps_mean"])
        lo.append(m["ci"][0])
        hi.append(m["ci"][1])
    return np.array(eps), np.array(lo), np.array(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="unused (no randomness); project convention")
    args = ap.parse_args()
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    print("output directory:", args.out.resolve())
    s_eps, s_lo, s_hi = load(SUR, "{c}_cf5_mc50_ep099")
    e_eps, e_lo, e_hi = load(EXA, "hddo_{c}_cf5")
    tau_s = np.loadtxt(SUR / "flip00_cf5_mc50_ep099/tau_pairs.csv", delimiter=",", skiprows=1)[:, 2]
    tau_e = np.loadtxt(EXA / "hddo_flip00_cf5/tau_pairs.csv", delimiter=",", skiprows=1)[:, 2]

    figstyle.use()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=figstyle.size(136, 72))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.90, bottom=0.2, wspace=0.27)
    ax.plot([0, 0.22], [0, 0.22], ls=":", color=C["base_line"], lw=0.75, label="estimate equals injected rate")
    for eps, lo, hi, col, mk, lab, dx in (
            (s_eps, s_lo, s_hi, C["base_line"], "s", "surrogate margin", 0.003),
            (e_eps, e_lo, e_hi, C["potential"], "o", "exact margin", -0.003)):
        ax.errorbar(TRUTH + dx, eps, yerr=[eps - lo, hi - eps], fmt=mk, color=col, ms=4, capsize=2, label=lab)
    ax.set_xlim(-0.015, 0.225)
    ax.set_ylim(-0.02, 0.45)
    ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("injected reversal rate")
    ax.set_ylabel("estimated reversal rate")
    ax.legend(loc="upper left", borderaxespad=0.1, handlelength=1.4)
    bins = np.linspace(0, 1, 41)
    bx.hist(tau_s, bins=bins, color=C["base_fill"], alpha=0.6)
    bx.hist(tau_s, bins=bins, histtype="step", color=C["base_line"], label="surrogate margin")
    bx.hist(tau_e, bins=bins, color=C["potential"], alpha=0.35)
    bx.hist(tau_e, bins=bins, histtype="step", color=C["potential"], label="exact margin")
    bx.axvline(0.5, color=C["base_line"], ls="--", lw=0.75)
    bx.set_yscale("log")
    bx.set_ylim(0.7, 3e4)
    bx.set_xlabel("estimated probability that\na label was reversed")
    bx.set_ylabel("comparisons")
    bx.legend(loc="upper right", borderaxespad=0.0, handlelength=0.8, handletextpad=0.4)
    for a, letter in ((ax, "a"), (bx, "b")):
        pos = a.get_position()
        fig.text(pos.x0 - 0.08, pos.y1 + 0.02, letter, fontsize=figstyle.PANEL_PT, fontweight="bold", va="bottom")
    fig.savefig(args.out / "figS1_two_estimators.pdf")
    fig.savefig(args.out / "figS1_two_estimators.png", dpi=200)
    print("exact", np.round(e_eps, 4), "surrogate", np.round(s_eps, 4))
    print("tau: surrogate >0.95:", int((tau_s > 0.95).sum()), "exact >0.5:", int((tau_e > 0.5).sum()), "n", len(tau_e))


if __name__ == "__main__":
    main()
