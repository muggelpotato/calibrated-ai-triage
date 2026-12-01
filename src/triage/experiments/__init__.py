"""Experiments behind the tables, figures and numbers of the paper."""

import logging

import numpy as np

from triage.experiments import (
    classifier,
    design_rule,
    false_rejects,
    human_aware,
    planning,
    policy_comparison,
    practice,
    savings,
    sensitivity,
    tail_risk,
)
from triage.tables import write_table

SEED = 2026

logger = logging.getLogger(__name__)


def run_all() -> None:
    """Compute all result tables."""
    # classifier and false_rejects share one random stream, in this order
    rng = np.random.default_rng(SEED)
    experiments = {
        "classifier": lambda: classifier.run(rng),
        "false_rejects": lambda: false_rejects.run(rng),
        "policy_comparison": policy_comparison.run,
        "savings": savings.run,
        "tail_risk": tail_risk.run,
        "planning": planning.run,
        "human_aware": human_aware.run,
        "design_rule": design_rule.run,
        "sensitivity": sensitivity.run,
        "practice": practice.run,
    }
    for name, run in experiments.items():
        logger.info("computing %s", name)
        write_table(name, run())
