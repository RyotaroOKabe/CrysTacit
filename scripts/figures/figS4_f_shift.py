"""Fig. S4: preference potential of guided and base structures, generated from the same seeds.
"""
import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402

logger = logging.getLogger(__name__)
SRC = Path(os.environ.get("CRYSTALPREF_DATA", "data")) / "generated/hddo_dsv9_screen12k_2026-09-01/scores_all.csv"
C = figstyle.COLORS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="unused (no randomness); project convention")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    logger.info("output directory: %s", args.out.resolve())
    figstyle.use()

    d = pd.read_csv(args.scores, dtype={"index": str})
    g = d[d.arm == "HDDO-dsv9"].set_index(["seed", "index"])["f_hat"]
    b = d[d.arm == "G0"].set_index(["seed", "index"])["f_hat"]
    assert len(g) == 11981 and len(b) == 11982 and g.notna().all() and b.notna().all()
    pooled = pd.DataFrame({"f": np.r_[g.values, b.values],
                           "guided": np.r_[np.ones(len(g)), np.zeros(len(b))]})
    pooled = pooled.sort_values("f", ascending=True).reset_index(drop=True)  # most preferred first
    fr = np.arange(1, 101)
    share = [100 * pooled["guided"].iloc[: max(1, int(len(pooled) * x / 100))].mean() for x in fr]
    pair = pd.concat([g.rename("g"), b.rename("b")], axis=1).dropna()

    fig, ax = plt.subplots(figsize=figstyle.size(89, 72), layout="constrained")
    bins = np.linspace(pooled["f"].min(), pooled["f"].max(), 45)
    ax.hist(b.values, bins=bins, histtype="stepfilled", color=C["base_fill"], alpha=0.45)
    ax.hist(b.values, bins=bins, histtype="step", color=C["base_line"], label="base")
    ax.hist(g.values, bins=bins, histtype="stepfilled", color=C["guided"], alpha=0.25)
    ax.hist(g.values, bins=bins, histtype="step", color=C["guided"], label="guided")
    ax.set_xlabel(r"preference potential $f$ (lower = preferred)")
    ax.set_ylabel("structures")
    ax.legend(loc="upper left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.55)
    ins = ax.inset_axes([0.60, 0.64, 0.37, 0.27])
    ins.plot(fr, share, color=C["guided"])
    ins.axhline(100 * len(g) / len(pooled), color=C["base_line"], ls=":", lw=0.75)
    ins.set_xlim(0, 100)
    ins.set_ylim(45, 100)
    ins.set_title("% guided in the lowest x% of $f$", fontsize=6)
    ins.tick_params(labelsize=6, length=2, pad=1)
    fig.savefig(args.out / "figS_f_shift.pdf")
    fig.savefig(args.out / "figS_f_shift.png", dpi=200)

    rec = dict(n_guided=len(g), n_unguided=len(b),
               median_f_guided=float(np.median(g)), median_f_unguided=float(np.median(b)),
               paired_n=len(pair), paired_frac_guided_lower_f=float((pair.g < pair.b).mean()),
               guided_share_top_pct={str(x): round(share[x - 1], 1) for x in (1, 5, 10, 25, 50)})
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
