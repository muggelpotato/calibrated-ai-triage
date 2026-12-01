"""Fig. 6: hit and false-reject rates of the typical inspector by prevalence."""

from itertools import pairwise
from typing import NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from triage.figures import style
from triage.inspector import TYPICAL_INSPECTOR, FloatOrArray
from triage.parameters import BASE_PREVALENCE
from triage.tables import read_table

HIT, FALSE_REJECT = style.DEFECTIVE, style.GOOD
TICKS = (0.5, 1, 2, 3, 5, 10, 20)


class Percent(NamedTuple):
    """Prevalence and rates in percent."""

    prevalence: FloatOrArray
    hit: FloatOrArray
    false_reject: FloatOrArray


def draw() -> Figure:
    outcomes = read_table("policy_comparison")["policies"]["ksdd2"][str(BASE_PREVALENCE)]
    usual = _percent(TYPICAL_INSPECTOR.reference_prevalence)
    manual = _percent(BASE_PREVALENCE)
    referred = _percent(outcomes["triage"]["referred_prevalence_pct"] / 100, referred=True)

    fig = style.new_figure(5.7)
    ax = style.add_axes(fig, 1.0, 0.95, 7.0, 4.6)
    _draw_curves(ax)
    _draw_steps(ax, usual, manual, referred)
    _label_steps(ax, usual, manual, referred)
    ax.set(xscale="log", xlim=(TICKS[0], TICKS[-1]), ylim=(0, 100))
    ax.set_xticks(TICKS, [f"{tick:g}" for tick in TICKS])
    ax.minorticks_off()
    ax.set_xlabel("prevalence among the parts the inspector sees (%)")
    ax.set_ylabel("rate (%)")
    return fig


def _percent(prevalence: FloatOrArray, referred: bool = False) -> Percent:
    rates = TYPICAL_INSPECTOR.rates(prevalence, referred)
    return Percent(100 * prevalence, 100 * rates.hit, 100 * rates.false_reject)


def _draw_curves(ax: Axes) -> None:
    prevalence = np.geomspace(0.005, 0.2, 300)
    all_parts, referred = _percent(prevalence), _percent(prevalence, referred=True)
    ax.plot(all_parts.prevalence, all_parts.hit, color=HIT, zorder=3)
    ax.plot(referred.prevalence, referred.hit, color=HIT, lw=1.1, ls=style.DASHED, zorder=3)
    ax.plot(all_parts.prevalence, all_parts.false_reject, color=FALSE_REJECT, zorder=3)
    labels = (
        (_percent(0.0095).hit + 2, "bottom", "hit rate $h$"),
        (_percent(0.0056, referred=True).hit - 3, "top", "hit rate $h$ on referred parts"),
        (_percent(0.016).false_reject + 2, "bottom", "false-reject rate $f$"),
    )
    for y, va, text in labels:
        ax.text(0.56, y, text, va=va, color=style.MUTED_INK)


def _draw_steps(ax: Axes, usual: Percent, manual: Percent, referred: Percent) -> None:
    """Arrows from the usual hit rate over manual inspection to the referred parts."""
    marker = {"ls": "", "marker": "o", "ms": 4.8, "mew": 0.9, "zorder": 3}
    for step in (usual, manual):
        ax.plot(step.prevalence, step.false_reject, color=FALSE_REJECT, **marker)
    hits = [(step.prevalence, step.hit) for step in (usual, manual, referred)]
    ax.plot(*zip(*hits, strict=True), color=HIT, **marker)

    arrow = {
        "arrowstyle": "-|>",
        "color": style.INK,
        "lw": 0.7,
        "shrinkA": 4,
        "shrinkB": 4,
    }
    for (start, end), curvature in zip(pairwise(hits), (0.3, 0), strict=True):
        ax.annotate("", end, start, arrowprops=arrow | {"connectionstyle": f"arc3,rad={curvature}"})


def _label_steps(ax: Axes, usual: Percent, manual: Percent, referred: Percent) -> None:
    line = {"arrowstyle": "-", "color": style.GUIDE, "lw": 0.5, "shrinkA": 1, "shrinkB": 3.5}
    label = {"ha": "center", "va": "center", "bbox": style.LABEL_BOX, "arrowprops": line}
    text = f"{usual.hit:.0f}% at one part in {100 / usual.prevalence:.0f} defective (assumed)"
    ax.annotate(text, (usual.prevalence, usual.hit), (6.4, 95.5), **label)
    text = f"{manual.hit:.0f}% under 100% manual\ninspection at {BASE_PREVALENCE:.0%}"
    ax.annotate(text, (manual.prevalence, manual.hit), (1.05, 87), linespacing=1, **label)
    text = f"{referred.hit:.0f}% on referred parts:\nabout the same prevalence,\nharder parts"
    x, y = 1.13 * referred.prevalence, referred.hit - 1
    ax.text(x, y, text, va="top", bbox=style.LABEL_BOX, linespacing=1)
