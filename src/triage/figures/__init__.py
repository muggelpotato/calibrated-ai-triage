"""Figures of the paper."""

import logging

from matplotlib import rc_context

from triage.config import FIGURES_DIR
from triage.figures import (
    cost_lines,
    design_chart,
    inspector_rates,
    outcomes,
    savings_range,
    scores,
    station,
    style,
    tail_calibration,
)

FIGURES = {
    "fig1_station": station.draw,
    "fig2_cost_lines": cost_lines.draw,
    "fig3_scores": scores.draw,
    "fig4_outcomes": outcomes.draw,
    "fig5_tail_calibration": tail_calibration.draw,
    "fig6_inspector_rates": inspector_rates.draw,
    "fig7_design_chart": design_chart.draw,
    "fig8_savings_range": savings_range.draw,
}

logger = logging.getLogger(__name__)


def draw_all() -> None:
    """Write the figures as PNG files at print size."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with rc_context(style.RC_PARAMS):
        for name, draw in FIGURES.items():
            logger.info("drawing %s", name)
            draw().savefig(FIGURES_DIR / f"{name}.png")
