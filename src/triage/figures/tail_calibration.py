"""Fig. 5: predicted and observed defect rates."""

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from triage.figures import style
from triage.parameters import BASE_PREVALENCE
from triage.tables import read_table

LIMITS = (1e-4, 1.6)

# layout in cm, rows measured from the bottom of the axes
HEIGHT = 4.3
COUNT_ROWS = {"defective": (4.98, style.INK), "images": (4.62, style.MUTED_INK)}


def draw() -> Figure:
    table = read_table("tail_risk")
    fig = style.new_figure(6.3)
    ax = style.add_axes(fig, 1.45, 0.95, 6.55, HEIGHT)
    _draw_accept_zone(ax, table["accept_threshold"])
    _draw_rates(ax, table["bins"])
    _draw_counts(ax, table["bins"])
    ax.set(xscale="log", yscale="log")
    for axis in (ax.xaxis, ax.yaxis):
        style.set_decade_ticks(axis, first=-4)
    ax.set(xlim=LIMITS, ylim=LIMITS)
    prevalence = f"{BASE_PREVALENCE:.0%} prevalence"
    ax.set_xlabel(f"predicted defect probability $p$ (bin mean, {prevalence})")
    ax.set_ylabel(f"observed defect rate,\nreweighted to {prevalence}")
    return fig


def _draw_accept_zone(ax: Axes, threshold: float) -> None:
    ax.axvspan(LIMITS[0], threshold, color=style.tint(style.ACCEPT, 0.12), lw=0)
    ax.text(1.3 * LIMITS[0], 1.25, "accept", va="top", color=style.MUTED_INK)
    ax.text(1.1 * threshold, 1.25, "$t_A$", va="top", size=style.LARGE)


def _draw_rates(ax: Axes, bins: list[dict[str, Any]]) -> None:
    ax.plot(LIMITS, LIMITS, color=style.GUIDE, lw=0.8, label="perfect calibration")
    observed = np.array([row["observed"] for row in bins])
    ends = np.array([[row["observed_ci"][end] for row in bins] for end in ("low", "high")])
    ax.errorbar(
        [row["predicted"] for row in bins],
        observed,
        yerr=abs(ends - observed),
        fmt="o",
        color=style.DEFECTIVE,
        elinewidth=0.9,
        label="observed rate (binomial 95% CI)",
    )
    ax.legend(loc="lower right")


def _draw_counts(ax: Axes, bins: list[dict[str, Any]]) -> None:
    """Numbers of defective and of all images above each bin."""
    transform = ax.get_xaxis_transform()
    for name, (height, color) in COUNT_ROWS.items():
        y = height / HEIGHT
        ax.text(-0.03, y, name, ha="right", va="center", color=color, transform=ax.transAxes)
        for row in bins:
            x, count = row["predicted"], row[name]
            ax.text(x, y, count, ha="center", va="center", color=color, transform=transform)
