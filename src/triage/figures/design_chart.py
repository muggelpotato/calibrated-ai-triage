"""Fig. 7: saving of triage over AI only by the inspector's rates on referred parts."""

from itertools import pairwise
from typing import Any, NamedTuple

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from triage.decision import needed_advantage
from triage.experiments.design_rule import SavingMap, saving_map
from triage.figures import style
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES
from triage.predictions import calibrate, load_splits
from triage.tables import read_table

LEVELS = (-1, 1, 5, 10, 15, 20, 100)
# about equal costs, then light to dark steps of the triage color
COLORS = (style.NEUTRAL, "#b0e0d3", "#78c6b2", "#37a790", "#028570", "#026151")
SCALE_WIDTH = 0.28  # in cm


class Marker(NamedTuple):
    """Marker of a station with a label, offset in points."""

    shape: str
    label: str
    offset: tuple[float, float]


MARKERS = {
    "typical_inspector": Marker("o", "typical inspector", (7, -9)),
    "see_inspectors": Marker(
        "s",
        "See\N{RIGHT SINGLE QUOTATION MARK}s inspectors\n(inspector model): {:.1f}%",
        (-7, -10),
    ),
    "siemens_workers": Marker("D", "Siemens workers\n(all parts): {:.1f}%", (7, 5)),
}


def draw() -> Figure:
    costs = CASE_STUDIES["ksdd2"].costs
    stream = calibrate(load_splits("ksdd2")).at_prevalence(BASE_PREVALENCE)
    fig = style.new_figure(6.5)
    ax = style.add_axes(fig, 1.0, 0.95, 5.25, 5.35)
    _draw_savings(ax, saving_map(stream, costs))
    _draw_regions(ax, 100 * needed_advantage(costs))
    _draw_stations(ax, read_table("design_rule")["stations"])
    ax.set(xlim=(0, 40), ylim=(10, 100))
    ax.grid(False)
    ax.set_xlabel("false-reject rate on referred parts $f$ (%)")
    ax.set_ylabel("hit rate on referred parts $h$ (%)")
    _draw_scale(style.add_axes(fig, 6.5, 0.95, SCALE_WIDTH, 5.35))
    return fig


def _draw_savings(ax: Axes, grid: SavingMap) -> None:
    hit, false_reject = 100 * grid.hit, 100 * grid.false_reject
    areas = ax.contourf(false_reject, hit, grid.saving_vs_ai_only_pct, levels=LEVELS, colors=COLORS)
    # thin edges close the gaps between neighboring areas
    areas.set(edgecolor="face", linewidth=0.3)


def _draw_regions(ax: Axes, advantage: float) -> None:
    """Design rule and the regions below it."""
    ax.axline((0, advantage), slope=1, color=style.INK, lw=0.9, ls=style.DASHED, zorder=3)
    along = {"rotation": 45, "rotation_mode": "anchor", "transform_rotates_text": True}
    ax.text(29, 29 + advantage + 1.3, "design rule (Eq. 4)", ha="center", va="bottom", **along)
    along |= {"ha": "center", "va": "center", "color": style.MUTED_INK}
    ax.text(31, 31 + advantage / 2 - 0.6, "no part referred", **along)
    ax.text(33.5, 33.5 - 7.5, "worse than chance", **along)


def _draw_stations(ax: Axes, stations: dict[str, Any]) -> None:
    for name, marker in MARKERS.items():
        station = stations[name]
        point = (100 * station["rates"]["false_reject"], 100 * station["rates"]["hit"])
        ax.plot(*point, marker.shape, ms=5.2, color="white", mec=style.INK, mew=0.9)
        ax.annotate(
            marker.label.format(station["saving_if_designed_for_rates_pct"]),
            point,
            marker.offset,
            textcoords="offset points",
            ha="left" if marker.offset[0] > 0 else "right",
            va="center",
            linespacing=1,
            bbox=style.LABEL_BOX,
        )


def _draw_scale(ax: Axes) -> None:
    inner = (f"{low}\N{EN DASH}{high}" for low, high in pairwise(LEVELS[1:-1]))
    names = (f"±{LEVELS[1]}", *inner, f"{LEVELS[-2]}+")
    for i, (color, name) in enumerate(zip(COLORS, names, strict=True)):
        ax.fill_between([0, 1], i, i + 1, color=color, lw=0)
        ax.text(1.35, i + 0.5, name, va="center", color=style.MUTED_INK)
    title = {"ha": "center", "va": "center", "color": style.MUTED_INK, "size": style.LARGE}
    x, y = 1.55 / SCALE_WIDTH, len(COLORS) / 2
    ax.text(x, y, "saving of triage over AI only (%)", rotation=90, **title)
    ax.set(xlim=(0, 1), ylim=(0, len(COLORS)))
    ax.set_axis_off()
