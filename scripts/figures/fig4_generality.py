"""Fig. 4: synthesizability and phonon case studies, from the result files.
"""
import argparse
import json
import logging
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402

logger = logging.getLogger(__name__)
C = figstyle.COLORS


EVAL = REPO / "results/2026-09-10_synth_icsd_demo/eval.json"
SCORES_S1 = REPO / "results/2026-09-27_synth_perstructure_scores/scores_S1.csv"
KAPPA = REPO / "results/2026-09-11_phonon_kappa_posthoc"
JUDGMENT_HK = REPO / "results/2026-09-10_phonon_highkappa/judgment_HK.json"
PLAIN_LABEL = {"e_hull_rule": "lower energy\nabove hull", "composition_only": "composition\nonly", "sym_rule": "higher\nsymmetry"}


def panel_a(ax, d: dict) -> None:
    keys = ["fhat", "e_hull_rule", "composition_only", "sym_rule"]
    rows = sorted(((k, d[k]) for k in keys), key=lambda kv: kv[1]["acc"], reverse=True)
    y = np.arange(len(rows))[::-1] * 1.35
    for yi, (k, v) in zip(y, rows):
        ours = k == "fhat"
        c = C["reported"] if ours else C["base_line"]  # same blue as (b)
        ax.plot([v["ci_low"], v["ci_high"]], [yi, yi], color=c, lw=1.5, zorder=4, solid_capstyle="butt")
        for xe in (v["ci_low"], v["ci_high"]):
            ax.plot([xe, xe], [yi - 0.16, yi + 0.16], color=c, lw=0.75, zorder=4)
        ax.plot([v["acc"]], [yi], "o", color=c, ms=4 if ours else 3, zorder=3,
                markeredgecolor="white", markeredgewidth=0.5)
        ax.text(v["acc"], yi + 0.40, f"{v['acc']:.3f}", ha="center", va="bottom",
                fontweight="bold" if ours else "normal")
    ax.axvline(0.5, color=C["base_line"], ls="--", lw=0.75, zorder=1)
    ax.text(0.51, y.min() - 0.42, "coin flip", ha="left", va="top")
    ax.set_xlim(0.40, 1.0)
    ax.set_ylim(y.min() - 0.95, y.max() + 0.75)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_yticks(y)
    labs = ax.set_yticklabels([("synthesizability\npotential" if k == "fhat" else PLAIN_LABEL[k])
                               for k, _ in rows])
    for lab, (k, _) in zip(labs, rows):
        lab.set_color("black")
        lab.set_fontweight("bold" if k == "fhat" else "normal")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("accuracy on held-out pairs (95% CI)")


def panel_b(ax) -> dict:
    df = pd.read_csv(SCORES_S1)
    rep, unr = df["f_win"].to_numpy(float), df["f_los"].to_numpy(float)  # lower = favored
    n = len(df)
    bins = np.linspace(min(rep.min(), unr.min()), max(rep.max(), unr.max()), 40)
    ax.hist(unr, bins=bins, histtype="stepfilled", color=C["base_fill"], alpha=0.45, lw=0)
    ax.hist(unr, bins=bins, histtype="step", color=C["base_line"], label="computed only")
    ax.hist(rep, bins=bins, histtype="stepfilled", color=C["reported"], alpha=0.35, lw=0)
    ax.hist(rep, bins=bins, histtype="step", color=C["reported"], label="synthesized")
    ax.set_xlabel("synthesizability potential $f$ (lower = favored)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.set_ylabel("structures")
    ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.1)
    allv = np.concatenate([rep, unr])
    lab = np.concatenate([np.ones(n), np.zeros(n)])
    order = np.argsort(allv, kind="stable")
    cum = np.cumsum(lab[order]) / np.arange(1, 2 * n + 1)
    frac = np.arange(1, 2 * n + 1) / (2 * n)
    return {"n": n, "top10_share_reported": float(lab[order[: int(round(0.1 * 2 * n))]].mean())}


def panel_c(ax, m_unguided: float, m_guided: float) -> dict:
    corp = pd.read_csv(KAPPA / "k5_corpus_resid.csv")
    k2 = json.loads((KAPPA / "k2_fhat_vs_kappa.json").read_text())
    pacc = k2["subsets"]["all_folds"]["omega_ac_max"]["pairwise_acc"]
    plo, phi = k2["subsets"]["all_folds"]["omega_ac_max"]["pairwise_acc_ci95"]
    w, yk = corp["omega_ac_max"].to_numpy(float), corp["log10_klat"].to_numpy(float)
    ax.scatter(w, yk, s=4, color=C["base_fill"], alpha=0.6, edgecolors="none", zorder=1)
    edges = np.array([0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 13, 20])
    xs, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (w >= lo) & (w < hi)
        if sel.sum() >= 20:
            xs.append(float(np.median(w[sel])))
            med.append(float(np.median(yk[sel])))
    ax.plot(xs, med, color=C["base_line"], marker="o", ms=2, zorder=3, label="binned median")
    ax.axvline(m_unguided, color=C["base_line"], lw=0.75, ls="--", zorder=2, label="median of unguided")
    ax.axvline(m_guided, color=C["guided"], lw=0.75, ls="--", zorder=2, label="median of guided")
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylim(-1.6, 3.3)
    ax.set_xlabel(r"top of the acoustic branch, $\omega_{\mathrm{ac,max}}$ (THz)")
    ax.set_ylabel("lattice thermal\n" + r"conductivity (W m$^{-1}$ K$^{-1}$)")
    ax.set_yticks([-1, 0, 1, 2, 3])
    ax.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.1)
    return {"n": len(corp), "pairwise_acc": pacc, "binned_x": xs, "binned_median_log10": med}


def panel_d(ax) -> dict:
    g0 = pd.read_csv(KAPPA / "kappa_hat_G0.csv")["omega_ac_max"].to_numpy(float)
    hk = pd.read_csv(KAPPA / "kappa_hat_HK.csv")["omega_ac_max"].to_numpy(float)
    j = json.loads(JUDGMENT_HK.read_text())["primary"]
    xmax = 12.0
    bins = np.linspace(0, xmax, 41)
    wg0, whk = np.full(len(g0), 1 / len(g0)), np.full(len(hk), 1 / len(hk))  # fraction per bin
    m0, mh = float(np.median(g0)), float(np.median(hk))
    ax.hist(g0, bins=bins, weights=wg0, histtype="stepfilled", color=C["base_fill"], alpha=0.45, lw=0)
    ax.hist(g0, bins=bins, weights=wg0, histtype="step", color=C["base_line"],
            label=f"unguided (median {m0:.1f} THz)")
    ax.hist(hk, bins=bins, weights=whk, histtype="stepfilled", color=C["guided"], alpha=0.30, lw=0)
    ax.hist(hk, bins=bins, weights=whk, histtype="step", color=C["guided"],
            label=f"guided (median {mh:.1f} THz)")
    top = ax.get_ylim()[1]
    ax.axvline(m0, color=C["base_line"], lw=0.75, ls="--")
    ax.axvline(mh, color=C["guided"], lw=0.75, ls="--")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, top * 1.05)
    ax.set_xlabel(r"$\omega_{\mathrm{ac,max}}$ of generated structures (THz) (higher = favored)")
    ax.set_ylabel("fraction of structures")
    ax.legend(loc="upper right", handlelength=1.2, borderaxespad=0.1)
    return {"median_G0": m0, "median_HK": mh, "n_G0": len(g0), "n_HK": len(hk), "wr": j["wr"],
            "n_wr": j["n"], "n_above_xmax": int((g0 > xmax).sum() + (hk > xmax).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="unused (no randomness); project convention")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    logger.info("output directory: %s", args.out.resolve())

    s1 = json.loads(EVAL.read_text())["primary_S1"]
    figstyle.use()
    fig = plt.figure(figsize=figstyle.size(183, 137))
    gs = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.34, left=0.125, right=0.985, top=0.945, bottom=0.075)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    panel_a(axa, s1)
    new_b = panel_b(axb)
    new_d = panel_d(axd)
    new_c = panel_c(axc, new_d["median_G0"], new_d["median_HK"])
    for ax, title in ((axa, "Synthesizability"), (axc, "Phonons")):
        pos = ax.get_position()
        fig.text(pos.x0, pos.y1 + 0.012, title, fontweight="bold", va="bottom")
    for ax, letter, dx in ((axa, "a", 0.12), (axb, "b", 0.06), (axc, "c", 0.075), (axd, "d", 0.06)):
        pos = ax.get_position()
        fig.text(pos.x0 - dx, pos.y1 + 0.012, letter, fontsize=figstyle.PANEL_PT, fontweight="bold", va="bottom")
    fig.savefig(args.out / "fig4_generality.pdf")
    fig.savefig(args.out / "fig4_generality.png", dpi=200)
    print("b", new_b)
    print("c", {k: new_c[k] for k in ("n", "pairwise_acc")})
    print("a", {k: s1[k]["acc"] for k in ("fhat", "e_hull_rule", "composition_only", "sym_rule")}, s1["n"])
    print(json.dumps({k: v for k, v in new_d.items()}))


if __name__ == "__main__":
    main()
