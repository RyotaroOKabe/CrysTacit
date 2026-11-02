"""Fig. 2: schematic of the procedure. Curves are illustrations, not data.

In panel b the guided curve is computed as base * exp(-f) / Z.
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402

C = figstyle.COLORS
W, H = 183.0, 150.0
ATOMS = ["#EE7733", "#0077BB", "#33BBEE", "#EE3377", "#009988", "#BBBBBB"]
LINE = C["base_line"]


def crystal(ax, x, y, s, atoms):
    """Draw a small cell at lower-left (x, y), side s, with atoms given as (u, v, color)."""
    d = 0.32 * s
    kw = dict(color=LINE, lw=0.6, solid_capstyle="round", zorder=3)
    ax.plot([x, x + s, x + s, x, x], [y, y, y + s * 0.8, y + s * 0.8, y], **kw)
    ax.plot([x + d, x + s + d, x + s + d, x + d, x + d], [y + d, y + d, y + s * 0.8 + d, y + s * 0.8 + d, y + d], **kw)
    for dx, dy in ((0, 0), (s, 0), (s, s * 0.8), (0, s * 0.8)):
        ax.plot([x + dx, x + dx + d], [y + dy, y + dy + d], **kw)
    for u, v, c in atoms:
        ax.add_patch(Circle((x + u * (s + d), y + v * (s * 0.8 + d)), 0.075 * s + 0.35, fc=c, ec=LINE, lw=0.4, zorder=4))


def arrow(ax, p, q, rad=0.0, lw=0.75, color=LINE, zorder=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=zorder))


def band_panel(ax, x, y, w, h, seed, flat):
    rng = np.random.default_rng(seed)
    box = Rectangle((x, y), w, h, fc="white", ec=LINE, lw=0.5, zorder=2)
    ax.add_patch(box)
    t = np.linspace(0, 1, 120)
    for i in range(7):
        e = y + h * (i + 0.5) / 7 + (0 if i != 3 else 0)
        if flat and i == 3:
            continue
        a, b, ph = rng.uniform(0.8, 2.0), rng.uniform(3, 7), rng.uniform(0, 6.3)
        line, = ax.plot(x + w * t, e + a * np.sin(b * t * 3.14 + ph) + 0.4 * a * np.sin(2.3 * b * t * 3.14 + ph),
                        color=LINE, lw=0.5, zorder=3)
        line.set_clip_path(box)
    ax.plot([x, x + w], [y + h / 2, y + h / 2], color=LINE, lw=0.4, ls=":", zorder=3)
    if flat:
        ax.plot(x + w * t, y + h / 2 + 0.25 * np.sin(14 * t), color=C["flat_band"], lw=1.6, zorder=4)


def check(ax, x, y, s=2.2):
    ax.plot([x, x + 0.4 * s, x + s], [y + 0.45 * s, y, y + s], color="black", lw=1.2, solid_capstyle="round",
            solid_joinstyle="round", zorder=6)


def panel_a(ax, atoms_a, atoms_b):
    for o in (2.0, 1.0):
        ax.add_patch(Rectangle((10 + o, 94 + o), 72, 47, fc="white", ec=C["base_fill"], lw=0.5, zorder=1))
    ax.add_patch(Rectangle((10, 94), 72, 47, fc="white", ec=LINE, lw=0.6, zorder=1.5))
    crystal(ax, 21, 122, 13, atoms_a)
    crystal(ax, 57, 122, 13, atoms_b)
    band_panel(ax, 16, 103, 25, 16, 3, True)
    band_panel(ax, 52, 103, 25, 16, 8, False)
    ax.plot([46.5, 46.5], [96, 139], color=LINE, lw=0.4, ls="--", zorder=2)
    ax.text(46.5, 128, "vs.", ha="center", va="center", zorder=6, bbox=dict(fc="white", ec="none", pad=1))
    ax.text(25, 98, "A", ha="center", va="center", fontweight="bold", zorder=6)
    check(ax, 28, 96.8)
    ax.text(32, 98, "preferred", ha="left", va="center", zorder=6)
    ax.text(64.5, 98, "B", ha="center", va="center", fontweight="bold", zorder=6)
    ax.add_patch(Circle((52, 87.5), 2.2, fc="white", ec=LINE, lw=0.8, zorder=3))
    t = np.linspace(0, np.pi, 40)
    ax.plot(52 + 4 * np.cos(t), 80.5 + 4 * np.sin(t), color=LINE, lw=0.8, zorder=3)
    ax.text(58, 85, "expert", ha="left", va="center")
    arrow(ax, (47.5, 85), (26, 93.5), rad=-0.25)


def panel_b(fig, ax, atoms_a, atoms_b):
    x = np.linspace(0, 1, 500)
    xa, xb = 0.3, 0.72
    base = np.exp(-((x - 0.5) / 0.26) ** 2) + 0.12
    f = 1.1 * np.exp(-((x - xb) / 0.09) ** 2) - 1.5 * np.exp(-((x - xa) / 0.075) ** 2)
    guided = base * np.exp(-f)
    guided *= base.sum() / guided.sum()  # same area
    da = fig.add_axes([108 / W, 102 / H, 70 / W, 28 / H])
    da.fill_between(x, base, color=C["base_fill"], alpha=0.45, lw=0)
    da.plot(x, base, color=LINE, label="base")
    da.fill_between(x, guided, color=C["guided"], alpha=0.25, lw=0)
    da.plot(x, guided, color=C["guided"], label="guided")
    da.set_xlim(0, 1)
    da.set_ylim(0, guided.max() * 1.1)
    da.set_xticks([])
    da.set_yticks([])
    da.set_ylabel("density")
    da.legend(loc="upper right", handlelength=1.2, borderaxespad=0)
    ia, ib = np.argmin(abs(x - xa)), np.argmin(abs(x - xb))
    arrow(da, (xa, base[ia]), (xa, guided[ia] * 0.98))
    arrow(da, (xb, base[ib]), (xb, guided[ib] * 1.02))
    fa = fig.add_axes([108 / W, 85 / H, 70 / W, 15 / H])
    fa.plot(x, f, color=C["potential"])
    fa.set_xlim(0, 1)
    fa.set_xticks([])
    fa.set_yticks([])
    fa.set_ylabel("$f$", rotation=0, labelpad=8, va="center")
    fa.set_xlabel("materials space")
    for a in (da, fa):
        for v in (xa, xb):
            a.axvline(v, color=LINE, ls=":", lw=0.5, zorder=0)
    arrow(ax, (101, 100), (101, 85))
    ax.text(99.5, 92.5, "preferred", rotation=90, ha="right", va="center")
    for v, atoms, lab, xoff in ((xa, atoms_a, "A", 11), (xb, atoms_b, "B", 11)):
        cx = 108 + 70 * v
        crystal(ax, cx - 6, 131.5, 9, atoms)
        ax.text(cx + xoff - 2, 134, lab, ha="left", va="center", fontweight="bold")
    check(ax, 108 + 70 * xa + 12.5, 132.8)


def panel_c(fig, ax, frames):
    rng = np.random.default_rng(42)
    a = fig.add_axes([32 / W, 24 / H, 112 / W, 45 / H])
    n = 60
    s = np.linspace(0, 1, n)
    a.axvspan(0, 0.085, facecolor="none", edgecolor=C["base_fill"], hatch="////", lw=0)
    a.text(0.0425, 1.015, "noise", transform=a.transAxes, ha="center", va="bottom")
    a.scatter(rng.normal(0.045, 0.008, 9), rng.normal(0.5, 0.03, 9), s=5, color=LINE, zorder=4)
    t0 = 0.075
    u = np.linspace(t0, 1, n)
    def walk(end):
        noise = np.cumsum(rng.normal(0, 0.012, n)) * (1 - s) ** 0.5
        noise -= noise[-1] * s
        return 0.5 + (end - 0.5) * s ** 1.4 + noise
    be, ge = [], []
    for end in (0.86, 0.75, 0.6, 0.5, 0.38, 0.22, 0.14):
        y = walk(end)
        be.append(y[-1])
        a.plot(u, y, color=LINE, lw=0.75, zorder=2)
        a.plot(u[-1], y[-1], "o", color=LINE, ms=2.5, zorder=3)
    for end in (0.40, 0.33, 0.27, 0.2, 0.16, 0.11):
        y = walk(end)
        ge.append(y[-1])
        a.plot(u, y, color=C["guided"], lw=0.9, zorder=2.5)
        a.plot(u[-1], y[-1], "o", color=C["guided"], ms=2.5, zorder=3.5)
    a.set_xlim(0, 1.0)
    a.set_ylim(0, 1)
    a.set_yticks([])
    ticks = [0.04, 0.38, 0.68, 0.985]
    a.set_xticks(ticks)
    a.set_xticklabels(["$T$", "$t$", "$t-1$", "$0$"])
    a.set_ylabel("preference potential $f$", labelpad=4)
    r = fig.add_axes([147 / W, 24 / H, 24 / W, 45 / H])
    yy = np.linspace(0, 1, 300)
    b_d = np.exp(-((yy - 0.5) / 0.26) ** 2)
    g_d = 1.6 * np.exp(-((yy - 0.24) / 0.11) ** 2)
    r.fill_betweenx(yy, b_d, color=C["base_fill"], alpha=0.45, lw=0)
    r.plot(b_d, yy, color=LINE)
    r.fill_betweenx(yy, g_d, color=C["guided"], alpha=0.3, lw=0)
    r.plot(g_d, yy, color=C["guided"])
    r.set_xlim(0, 2.3)
    r.set_ylim(0, 1)
    r.axis("off")
    r.text(1.08, 0.62, "base", ha="left", va="center")
    r.text(1.68, 0.24, "guided", ha="left", va="center")
    arrow(ax, (24, 69), (24, 24))
    ax.text(22.5, 46.5, "preferred, more likely generated", rotation=90, ha="right", va="center")
    xs = [32 + 112 * t for t in ticks]
    for i, (xc, atoms) in enumerate(zip(xs, frames)):
        crystal(ax, xc - 5.5, 3, 9, atoms)
        if i < 3:
            arrow(ax, (xc + 8, 7), (xs[i + 1] - 7, 7))
    ax.text(14, 8, "crystal diffusion\nmodel", ha="center", va="center")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="seed of the synthetic curves is fixed at 42")
    args = ap.parse_args()
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    print("output directory:", args.out.resolve())
    figstyle.use()
    fig = plt.figure(figsize=figstyle.size(W, H))
    ax = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_clip_on(False)
    overlay = fig.add_axes([0, 0, 1, 1], zorder=10, facecolor="none")
    overlay.set_xlim(0, W)
    overlay.set_ylim(0, H)
    overlay.axis("off")
    atoms_a = [(0.2, 0.2, ATOMS[1]), (0.25, 0.25, ATOMS[5]), (0.45, 0.45, ATOMS[0]), (0.75, 0.75, ATOMS[3]), (0.72, 0.3, ATOMS[4])]
    atoms_b = [(0.25, 0.2, ATOMS[0]), (0.8, 0.2, ATOMS[1]), (0.5, 0.55, ATOMS[5]), (0.45, 0.68, ATOMS[3]), (0.62, 0.72, ATOMS[4])]
    frames = [[(0.2, 0.2, ATOMS[0]), (0.4, 0.55, ATOMS[1]), (0.25, 0.75, ATOMS[5]), (0.55, 0.7, ATOMS[4]), (0.75, 0.82, ATOMS[3])],
              [(0.3, 0.3, ATOMS[1]), (0.35, 0.4, ATOMS[0]), (0.28, 0.25, ATOMS[3]), (0.3, 0.45, ATOMS[4]), (0.7, 0.75, ATOMS[5])],
              [(0.3, 0.75, ATOMS[0]), (0.25, 0.48, ATOMS[3]), (0.45, 0.3, ATOMS[1]), (0.52, 0.42, ATOMS[5]), (0.32, 0.22, ATOMS[4])],
              [(0.3, 0.3, ATOMS[1]), (0.28, 0.42, ATOMS[5]), (0.3, 0.55, ATOMS[4]), (0.38, 0.5, ATOMS[3]), (0.7, 0.68, ATOMS[0])]]
    panel_a(ax, atoms_a, atoms_b)
    panel_b(fig, overlay, atoms_a, atoms_b)
    panel_c(fig, overlay, frames)
    for x, y, letter in ((2, 141, "a"), (92, 141, "b"), (2, 70, "c")):
        fig.text(x / W, y / H, letter, fontsize=figstyle.PANEL_PT, fontweight="bold", va="bottom")
    fig.savefig(args.out / "fig2_overview.pdf")
    fig.savefig(args.out / "fig2_overview.png", dpi=200)


if __name__ == "__main__":
    main()
