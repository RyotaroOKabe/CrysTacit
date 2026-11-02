"""Fig. S3: win rates of the guided generator against the base model, per seed and pooled.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402

HUM = REPO / "results/2026-08-31_labelset_blind/results.json"
FUN = REPO / "results/2026-08-31_labelset_wr/paired_wr_w0.2.json"
C = figstyle.COLORS


def load():
    h = json.loads(HUM.read_text())
    f = json.loads(FUN.read_text())["contrasts"]
    rows = []
    for seed in ("s42", "s43", "s44"):
        v = h["P56_per_seed"][seed]
        rows.append(("human", f"seed {seed[1:]}", v["wr"], v["ci"], v["n_decisive"], None))
    p = h["P56_pooled"]
    rows.append(("human", "pooled", p["wr"], p["ci"], p["n_decisive"], p["p_one_sided"]))
    for seed in ("s42", "s43", "s44"):
        e = f[f"HDDO-dsv9-{seed}:G0-{seed}"]["extended"]
        rows.append(("score", f"seed {seed[1:]}", e["wr"], e["ci95"], e["n"], None))
    e = f["HDDO-dsv9-pool:G0-pool"]["extended"]
    rows.append(("score", "pooled", e["wr"], e["ci95"], e["n"], e["p_sign_one_sided"]))
    return rows, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="unused (no randomness); project convention")
    args = ap.parse_args()
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    print("output directory:", args.out.resolve())
    rows, _ = load()

    figstyle.use()
    fig, ax = plt.subplots(figsize=figstyle.size(120, 88))
    fig.subplots_adjust(left=0.12, right=0.985, top=0.985, bottom=0.135)
    ys = []
    for i, (judge, lab, wr, ci, n, pv) in enumerate(rows):
        y = 8 - i - (1 if i >= 4 else 0)
        ys.append(y)
        col = C["experts"] if judge == "human" else C["score"]
        pooled = lab == "pooled"
        ax.plot(ci, [y, y], color=col, lw=2.0 if pooled else 1.0, solid_capstyle="butt", zorder=2)
        ax.plot([wr], [y], "o" if judge == "human" else "s", color=col, ms=6 if pooled else 4, zorder=3)
        ax.text(wr, y + (0.36 if pooled else 0.28), f"{wr:.3f}", ha="center", fontweight="bold" if pooled else "normal", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    for y, (_, _, _, _, n, _) in zip(ys, rows):
        ax.text(0.79, y, f"n = {n}", ha="left", va="center")
    ax.axvline(0.5, color=C["base_line"], ls="--", lw=0.75, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows])
    ax.text(0.352, ys[0] + 0.75, "judged by a blinded rater", style="italic", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(0.352, ys[4] + 0.75, "judged by the bandwidth score", style="italic", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(0.35, 0.87)
    ax.set_ylim(min(ys) - 0.9, max(ys) + 1.5)
    ax.set_xlabel("win rate against the base model (95% CI)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    fig.savefig(args.out / "figS3_win_rates.pdf")
    fig.savefig(args.out / "figS3_win_rates.png", dpi=200)
    for judge, lab, wr, ci, n, pv in rows:
        print(f"{judge:6s} {lab:8s} {wr:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] n={n}" + (f" p={pv:.3g}" if pv is not None else ""))


if __name__ == "__main__":
    main()
