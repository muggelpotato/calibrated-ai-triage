"""Colors, fonts and layout of the figures."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure

CM = 1 / 2.54  # in inches
COLUMN_WIDTH = 8.25  # in cm


def tint(color: str, share: float) -> str:
    """Mix a share of the color with white."""
    return to_hex(1 - share * (1 - np.array(to_rgb(color))))


GOOD = ACCEPT = "#2E74B5"
DEFECTIVE = REJECT = "#E36C09"
REFER = TRIAGE = "#00A087"
MANUAL_INSPECTION, AI_ONLY = "#d3d2cc", "#8f8e88"
NEUTRAL = "#f0efec"
ZONE_COLORS = {
    "accept": tint(ACCEPT, 0.22),
    "refer": tint(REFER, 0.40),
    "reject": tint(REJECT, 0.22),
}

INK, MUTED_INK = "#0b0b0b", "#52514e"
GUIDE, AXIS, GRID = "#898781", "#c3c2b7", "#e1e0d9"

LARGE = 7.5  # text size of titles and axis labels
DASHED = (0, (4, 2))
LABEL_BOX = {"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.9}

_TICKS = {
    "color": AXIS,
    "labelcolor": MUTED_INK,
    "major.size": 2.5,
    "major.width": 0.5,
    "major.pad": 2,
    "minor.size": 1.5,
    "minor.width": 0.4,
}
RC_PARAMS = {
    "savefig.dpi": 300,
    "font.sans-serif": ["Calibri", "Carlito", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.0,
    "mathtext.fontset": "custom",  # formulas in the font of the text
    "mathtext.cal": "sans",
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": MUTED_INK,
    "axes.labelpad": 3,
    "axes.labelsize": LARGE,
    "axes.titlelocation": "left",
    "axes.titlepad": 4,
    "axes.titlesize": LARGE,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.labelcolor": "black",
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.2,
    "lines.linewidth": 1.4,
    "lines.solid_capstyle": "round",
    "lines.markersize": 4.6,
    "lines.markeredgecolor": "white",
    "lines.markeredgewidth": 0.8,
    **{f"{axis}tick.{name}": value for axis in "xy" for name, value in _TICKS.items()},
}


def new_figure(height: float) -> Figure:
    """Figure as wide as a column of the paper, with its height in cm."""
    return Figure(figsize=(COLUMN_WIDTH * CM, height * CM))


def add_axes(fig: Figure, left: float, bottom: float, width: float, height: float) -> Axes:
    """Axes placed in cm from the lower left corner of the figure."""
    fig_width, fig_height = fig.get_size_inches() / CM
    return fig.add_axes(
        (left / fig_width, bottom / fig_height, width / fig_width, height / fig_height)
    )


def set_decade_ticks(axis: Axis, first: int, step: int = 1) -> None:
    """Ticks at the powers of ten up to 1, of which every `step`-th is labeled."""
    exponents = np.arange(first, 1)
    labeled = exponents[::step]
    axis.set_ticks(10.0**labeled, ["1" if n == 0 else f"$10^{{{n}}}$" for n in labeled])
    axis.set_ticks(10.0**exponents, labels=[], minor=True)
