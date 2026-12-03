"""Shared matplotlib styling so every saved figure looks like one system."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # file output only: no GUI backend needed (safe on any machine)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402

DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", [config.BLUE, "#f0efec", config.RED]
)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": config.SURFACE,
        "axes.facecolor": config.SURFACE,
        "savefig.facecolor": config.SURFACE,
        "axes.edgecolor": config.AXIS,
        "axes.labelcolor": config.INK_2,
        "axes.titlecolor": config.INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": config.GRID,
        "grid.linewidth": 0.8,
        "xtick.color": config.MUTED,
        "ytick.color": config.MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": config.INK,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "lines.linewidth": 2.0,
    })


def save(fig, name: str) -> str:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return str(path)
