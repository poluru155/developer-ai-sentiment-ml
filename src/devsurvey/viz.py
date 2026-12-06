"""Shared figure style and small statistical helpers, so every figure in the project looks like one system."""

from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")  # headless: figures are written to disk, never shown

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from . import config as C

# Colour-blind-safe palette (Okabe-Ito based). Semantic roles are fixed so colour always means the same thing.
INK = "#1b2430"
MUTED = "#6b7788"
GRID = "#e4e8ee"
BLUE = "#2f6fbb"  # primary series / "favorable"
ORANGE = "#e08a1e"  # secondary series / "unfavorable"
GREEN = "#2a9d6f"  # good / improvement
RED = "#c8453d"  # bad / warning
PURPLE = "#7a5bb5"
TEAL = "#2b8a98"
GREY = "#9aa5b4"
# Diverging sentiment ramp, very unfavorable -> very favorable
SENTIMENT_COLORS = ["#b2432f", "#e39a6b", "#c9ced6", "#7fb0d8", "#2f6fbb"]
CYCLE = [BLUE, ORANGE, GREEN, PURPLE, TEAL, RED, GREY]


def apply_style() -> None:
    """Set matplotlib defaults once; safe to call repeatedly."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "axes.prop_cycle": mpl.cycler(color=CYCLE),
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
        }
    )


apply_style()


def save(fig: Figure, name: str, *, subtitle: str | None = None, source: bool = True) -> str:
    """Write a figure to reports/figures/<name>.png and close it.

    A footer carries the method note (``subtitle``) on the left and the data source on the right, so an exported
    figure stays self-explanatory when pasted into a slide. The footer is positioned from the *measured* extent of
    the figure, so it can never collide with rotated tick labels or long axis labels.
    """
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    if subtitle or source:
        fig.canvas.draw()
        tight = fig.get_tightbbox(fig.canvas.get_renderer())  # inches
        width_in, height_in = fig.get_size_inches()
        y = tight.y0 / height_in - 0.018
        x_left = tight.x0 / width_in
        line = 0.2 / height_in  # one footer line, in figure fractions
        if subtitle:
            fig.text(x_left, y, subtitle, ha="left", va="top", fontsize=8.5, color=MUTED, style="italic")
            y -= line
        if source:
            fig.text(
                x_left,
                y,
                "Source: Stack Overflow Developer Survey 2026 (extract)",
                ha="left",
                va="top",
                fontsize=7.5,
                color=MUTED,
            )
    path = C.FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def wilson_ci(successes: np.ndarray | int, n: np.ndarray | int, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a proportion. Better than the normal approximation for small n or extreme p."""
    k = np.asarray(successes, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"
