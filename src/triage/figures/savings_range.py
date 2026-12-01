"""Fig. 8: saving of triage across the input ranges of Tab. 1."""

from typing import Any, NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from triage.figures import style
from triage.parameters import RANGES
from triage.tables import read_table

LABELS = {
    "escape_cost": "Escape cost, EUR {}",
    "false_reject_cost": "False-reject cost, EUR {}",
    "labor_per_hour": "Labor cost, EUR {} per hour",
    "inspection_seconds": "Inspection time, {} s",
    "prevalence": "Prevalence, {}%",
    "hit_rate": "Hit rate $h$, {}%",
    "false_reject_rate": "False-reject rate $f$, {}%",
    "reaction": "Reaction $k$ to prevalence, {}",
    "skill_factor": r"Skill factor $\delta$ on referred parts, {}",
}

# layout in cm
HEIGHT = 6.4
LEFT, GAP, WIDTH = 3.85, 0.25, 2.0


class Panel(NamedTuple):
    column: str
    title: str
    limits: tuple[float, float]
    ticks: range


PANELS = (
    Panel("vs_ai_only_pct", "over AI only", (-5, 35), range(0, 31, 10)),
    Panel("vs_manual_inspection_pct", "over 100% manual\ninspection", (50, 90), range(50, 91, 10)),
)


def draw() -> Figure:
    table = read_table("sensitivity")
    inputs = sorted(LABELS, key=lambda name: _span(table["single_inputs"][name]))
    fig = style.new_figure(HEIGHT)
    for i, panel in enumerate(PANELS):
        ax = style.add_axes(fig, LEFT + i * (WIDTH + GAP), 1.35, WIDTH, 4.35)
        _draw_panel(ax, panel, table, inputs)
    left, right = fig.axes
    combinations = table["inspector_combinations"]["count"]
    first = rf"$h$, $f$, $k$ and $\delta$, all {combinations} combinations"
    left.set_yticks(range(len(inputs) + 1), [first, *map(_label, inputs)])
    right.spines["left"].set_visible(False)

    x, y = (LEFT + WIDTH + GAP / 2) / style.COLUMN_WIDTH, 0.62 / HEIGHT
    title = {"ha": "center", "va": "bottom", "color": style.MUTED_INK, "size": style.LARGE}
    fig.text(x, y, "saving of triage (%)", **title)
    entries = right.get_legend_handles_labels()
    fig.legend(*entries, loc="lower center", ncol=3, columnspacing=1.4)
    return fig


def _span(savings: dict[str, Any]) -> float:
    """Change of the saving over AI only between the ends of a range."""
    return abs(savings["high"]["vs_ai_only_pct"] - savings["low"]["vs_ai_only_pct"])


def _label(name: str) -> str:
    template = LABELS[name]
    scale = 100 if "%" in template else 1
    low, high = (f"{round(scale * end, 2):g}" for end in RANGES[name])
    return template.format(f"{low}\N{EN DASH}{high}")


def _draw_panel(ax: Axes, panel: Panel, table: dict[str, Any], inputs: list[str]) -> None:
    """Savings at both ends of each range, in bars that include the base case."""
    base = table["base"][panel.column]
    savings = [table["single_inputs"][name] for name in inputs]
    low, high = ([row[end][panel.column] for row in savings] for end in ("low", "high"))
    rows = np.arange(1, len(inputs) + 1)
    combinations = list(table["inspector_combinations"][panel.column].values())

    bar = {"color": style.TRIAGE, "lw": 1.2}
    values = np.array([low, high, [base] * len(inputs)])
    ax.plot([values.min(axis=0), values.max(axis=0)], [rows, rows], **bar)
    ax.plot(combinations, [0, 0], **bar | {"lw": 2.6, "solid_capstyle": "butt"})
    marker = {"ls": "", "marker": "o", "ms": 4.4}
    ax.plot(low, rows, color="white", mec=style.TRIAGE, mew=1.1, label="low value", **marker)
    ax.plot(high, rows, color=style.TRIAGE, mew=0.6, label="high value", **marker)
    ax.axvline(base, color=style.MUTED_INK, lw=0.6, ls=(0, (3, 2)), zorder=1, label="base case")
    ax.axvline(0, color=style.AXIS, lw=0.6, zorder=1)

    ax.set_title(panel.title, loc="center", linespacing=1.05)
    ax.set(xlim=panel.limits, ylim=(-0.7, rows[-1] + 0.65), xticks=panel.ticks, yticks=[])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
