"""Fig. 3: calibrated defect probabilities of the test images."""

from collections.abc import Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from triage.decision import Thresholds
from triage.figures import style
from triage.inspector import TYPICAL_INSPECTOR
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES
from triage.policies import triage
from triage.predictions import calibrate, load_splits
from triage.stats import count_labels
from triage.stream import Stream

P_MAX = 1.6

# heights on the vertical axis
ROWS = {"AI only": 0.335, "triage": 1.005, "defective": 1.85, "good": 2.75}
STRIP_HEIGHT, JITTER = 0.57, 0.26
BAND_TOP, HEADER, TOP = 3.12, 3.20, 3.85


class Panel(NamedTuple):
    """Panel of one data set, placed in cm."""

    title: str
    bottom: float
    height: float
    first_decade: int
    tick_step: int
    accepted_label: float  # position as a multiple of the lowest accepted probability

    @property
    def p_min(self) -> float:
        return 10.0**self.first_decade


PANELS = {
    "casting": Panel("Casting benchmark", 3.88, 2.1175, -8, 2, accepted_label=3),
    "ksdd2": Panel("KolektorSDD2", 0.95, 2.31, -5, 1, accepted_label=0.625),
}


def draw() -> Figure:
    rng = np.random.default_rng(3)
    fig = style.new_figure(6.0775)
    for dataset, panel in PANELS.items():
        stream = calibrate(load_splits(dataset)).at_prevalence(BASE_PREVALENCE)
        costs = CASE_STUDIES[dataset].costs
        thresholds = triage(stream, TYPICAL_INSPECTOR, costs).thresholds
        ax = style.add_axes(fig, 1.5, panel.bottom, 6.53, panel.height)
        _draw_decisions(ax, panel, thresholds, costs.ai_threshold)
        _draw_images(ax, stream, thresholds, rng)
        _label_counts(ax, panel, stream, thresholds)
        _set_axes(ax, panel)
    bottom = fig.axes[-1]
    bottom.set_xlabel(f"calibrated defect probability $p$ at {BASE_PREVALENCE:.0%} prevalence")
    return fig


def _draw_decisions(ax: Axes, panel: Panel, thresholds: Thresholds, ai_threshold: float) -> None:
    """Strips with the decisions of triage and of AI only, and the band behind the images."""
    _draw_strip(ax, "triage", [panel.p_min, *thresholds, P_MAX], ["accept", "refer", "reject"])
    _draw_strip(ax, "AI only", [panel.p_min, ai_threshold, P_MAX], ["accept", "reject"])
    band = style.tint(style.REFER, 0.16)
    ax.fill_between(thresholds, ROWS["triage"], BAND_TOP, color=band, lw=0)
    line = {"color": style.MUTED_INK, "lw": 0.7, "solid_capstyle": "butt"}
    ax.plot([ai_threshold] * 2, [ROWS["AI only"] - STRIP_HEIGHT / 2, BAND_TOP], **line)
    label = f"$p$ = {ai_threshold:.2f}"
    ax.text(ai_threshold / 1.15, ROWS["AI only"], label, ha="right", va="center", zorder=5)


def _draw_strip(ax: Axes, row: str, edges: Sequence[float], actions: Sequence[str]) -> None:
    bottom, top = ROWS[row] - STRIP_HEIGHT / 2, ROWS[row] + STRIP_HEIGHT / 2
    for (left, right), action in zip(pairwise(edges), actions, strict=True):
        color = style.ZONE_COLORS[action]
        ax.fill_between([left, right], bottom, top, color=color, ec="white", lw=0.8, zorder=4)
        ax.text(_middle(left, right), ROWS[row], action, ha="center", va="center", zorder=5)


def _draw_images(
    ax: Axes, stream: Stream, thresholds: Thresholds, rng: np.random.Generator
) -> None:
    """One dot per test image and a ring around each defective image in the referral band."""
    # sorted, so that the jitter does not depend on the order of the images
    order = np.lexsort((stream.probability, stream.defective))
    probability, defective = stream.probability[order], stream.defective[order] == 1
    y = np.where(defective, ROWS["defective"], ROWS["good"])
    y += rng.uniform(-JITTER, JITTER, y.size)
    for group, color in ((~defective, style.GOOD), (defective, style.DEFECTIVE)):
        x = probability[group]
        ax.scatter(x, y[group], s=5, color=color, ec="white", linewidths=0.15, zorder=6)
    ringed = defective & stream.zones(thresholds).refer[order]
    x = probability[ringed]
    ax.scatter(x, y[ringed], s=30, color="none", ec=style.INK, linewidths=0.6, zorder=7)


def _label_counts(ax: Axes, panel: Panel, stream: Stream, thresholds: Thresholds) -> None:
    zones = stream.zones(thresholds)
    referred = count_labels(stream.defective[zones.refer])
    label = f"{referred['images']} referred"
    if referred["defective"]:
        label += f", {referred['defective']} defective"
    ax.text(_middle(*thresholds), HEADER, label, ha="center", va="bottom")

    accepted = stream.probability[zones.accept & (stream.defective == 1)]
    label = f"{accepted.size} of {stream.defective.sum()}\naccepted"
    ax.text(
        accepted.min() * panel.accepted_label,
        ROWS["defective"],
        label,
        ha="left" if panel.accepted_label > 1 else "right",
        va="center",
        linespacing=1,
    )


def _set_axes(ax: Axes, panel: Panel) -> None:
    ax.text(panel.p_min * 1.25, HEADER, panel.title, va="bottom", size=style.LARGE, weight="bold")
    ax.set_xscale("log")
    style.set_decade_ticks(ax.xaxis, panel.first_decade, panel.tick_step)
    ax.set_yticks(list(ROWS.values()), list(ROWS))
    ax.set(xlim=(panel.p_min, P_MAX), ylim=(0, TOP))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)


def _middle(left: float, right: float) -> float:
    """Middle on the logarithmic axis."""
    return np.sqrt(left * right)
