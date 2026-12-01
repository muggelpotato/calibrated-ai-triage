"""Fig. 2: expected cost per part of the three actions."""

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from triage.decision import Thresholds, action_costs
from triage.figures import style
from triage.inspector import TYPICAL_INSPECTOR, Rates
from triage.parameters import BASE_PREVALENCE, CASE_STUDIES
from triage.tables import read_table

P_MAX, COST_MAX = 0.09, 7 / 6


def draw() -> Figure:
    table = read_table("design_rule")
    fig = style.new_figure(7.9)
    ax = style.add_axes(fig, 1.25, 3.1, 6.7, 4.6)
    _draw_zones(ax, Thresholds(**table["example"]["thresholds"]))
    _draw_costs(ax, Rates(**table["stations"]["typical_inspector"]["rates"]))
    _draw_example(ax, table["example"])
    ax.set(xlim=(0, P_MAX), ylim=(0, COST_MAX), xticks=[0, 0.02, 0.04, 0.06, 0.08])
    ax.xaxis.set_major_formatter("{x:g}")
    ax.set_xlabel(f"calibrated defect probability $p$, shown up to {P_MAX:g}")
    ax.set_ylabel("expected cost per part (EUR)")
    return fig


def _draw_zones(ax: Axes, thresholds: Thresholds) -> None:
    accept, reject = thresholds
    ax.axvspan(0, accept, color=style.tint(style.ACCEPT, 0.10), lw=0)
    ax.axvspan(accept, reject, color=style.tint(style.REFER, 0.14), lw=0)
    ax.axvspan(reject, P_MAX, color=style.tint(style.REJECT, 0.10), lw=0)

    transform = ax.get_xaxis_transform()
    label = {"ha": "center", "color": style.MUTED_INK, "transform": transform}
    ax.text(accept / 2, 0.62, "accept", va="center", rotation=90, **label)
    ax.text(0.038, 0.983, "refer", va="top", **label)
    ax.text(0.0675, 0.983, "reject", va="top", **label)
    for threshold, symbol in ((accept, "$t_A$"), (reject, "$t_R$")):
        x = threshold + 0.0008
        ax.text(x, 0.0143, symbol, va="bottom", size=style.LARGE, transform=transform)


def _draw_costs(ax: Axes, rates_on_referred_parts: Rates) -> None:
    costs = CASE_STUDIES["ksdd2"].costs
    p = np.array([0, P_MAX])
    assumed = action_costs(p, costs, TYPICAL_INSPECTOR.rates(BASE_PREVALENCE))
    actual = action_costs(p, costs, rates_on_referred_parts)

    (accept,) = ax.plot(p, assumed.accept, color=style.ACCEPT, zorder=3)
    (reject,) = ax.plot(p, assumed.reject, color=style.REJECT, zorder=3)
    (refer,) = ax.plot(p, assumed.refer, color=style.REFER, zorder=3)
    (refer_actual,) = ax.plot(p, actual.refer, color=style.REFER, lw=1.2, ls=style.DASHED, zorder=3)
    ai_only = ax.axvline(
        costs.ai_threshold, ymax=0.86, color=style.AI_ONLY, lw=0.9, ls=(0, (1.2, 1.6))
    )
    legend = {
        r"accept, $C_A = p \cdot c_E$": accept,
        "refer, $C_H$ as triage assumes": refer,
        "refer, $C_H$ on referred parts": refer_actual,
        r"reject, $C_R = (1 - p) \cdot c_F$": reject,
        "AI-only threshold": ai_only,
    }
    ax.legend(
        legend.values(),
        legend.keys(),
        loc="upper left",
        bbox_to_anchor=(-0.14, -0.2),
        handlelength=2.2,
        labelspacing=0.35,
    )


def _draw_example(ax: Axes, example: dict[str, Any]) -> None:
    p, cost = example["probability"], example["expected_costs"]["refer"]
    ax.plot(p, cost, "o", color=style.REFER, zorder=3)
    label = f"$p$ = {p:g}\nEUR {cost:.2f}"
    y = cost - 0.035 * COST_MAX
    ax.text(p + 0.0016, y, label, va="top", color=style.MUTED_INK, linespacing=1.1)
