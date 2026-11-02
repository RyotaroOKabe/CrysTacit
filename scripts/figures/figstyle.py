"""Helpers for the shared figure style. Color roles and sizes used by all figures."""
from pathlib import Path

import matplotlib.pyplot as plt

STYLE = Path(__file__).resolve().parent / "figstyle.mplstyle"
PANEL_PT = 16  # The Nature guide says 8 pt; revisit just before submission.
COLORS = {
    "guided": "#EE7733",
    "base_fill": "#BBBBBB",
    "base_line": "#444444",
    "experts": "#0077BB",
    "score": "#EE3377",
    "potential": "#009988",
    "new": "#CC3311",
    "reported": "#33BBEE",
    "flat_band": "#DDAA33",
    "spin_up": "#CC3311",
    "spin_down": "#0077BB",
}


def use() -> None:
    """Apply the shared style to the current session."""
    plt.style.use(STYLE)


def size(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Return a Matplotlib figure size in inches from millimeters at print size."""
    return width_mm / 25.4, height_mm / 25.4


def panel_label(ax, letter: str, x: float = -0.12, y: float = 1.04) -> None:
    """Write a panel letter at the upper left, outside the axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=PANEL_PT, fontweight="bold",
            va="bottom", ha="left", color="black")
