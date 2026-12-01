"""Model inputs in EUR (Tab. 1 and Section 6); the paper names sources and assumptions."""

from dataclasses import dataclass

# ECB reference rates, annual averages 2025
INR_PER_EUR = 98.5239
USD_PER_EUR = 1.13

PREVALENCES = (0.01, 0.03, 0.10)
BASE_PREVALENCE = 0.03

PARTS_PER_YEAR = 500_000
INVESTMENT = 60_000.0
RUNNING_COSTS_PER_YEAR = 8_000.0
FULL_TIME_HOURS_PER_YEAR = 1_568.0


@dataclass(frozen=True)
class Costs:
    escape: float
    false_reject: float
    inspection: float

    @property
    def ai_threshold(self) -> float:
        """Probability at which accepting and rejecting cost the same."""
        return self.false_reject / (self.false_reject + self.escape)

    @property
    def error_cost_at_ai_threshold(self) -> float:
        """Expected error cost of a part at the AI-only threshold."""
        return self.ai_threshold * self.escape


@dataclass(frozen=True)
class CaseStudy:
    escape_cost: float
    false_reject_cost: float
    labor_per_hour: float
    inspection_seconds: float = 20.0

    @property
    def costs(self) -> Costs:
        inspection = self.labor_per_hour * self.inspection_seconds / 3600
        return Costs(self.escape_cost, self.false_reject_cost, inspection)


CASE_STUDIES = {
    "ksdd2": CaseStudy(escape_cost=50.0, false_reject_cost=1.0, labor_per_hour=26.38),
    "casting": CaseStudy(
        escape_cost=15_000 / INR_PER_EUR,
        false_reject_cost=300 / INR_PER_EUR,
        labor_per_hour=73.767 / INR_PER_EUR,
    ),
}

# Low and high ends varied on KolektorSDD2
RANGES = {
    "prevalence": (0.01, 0.10),
    "inspection_seconds": (10.0, 56.0),
    "false_reject_cost": (0.15 / USD_PER_EUR, 2.36 / USD_PER_EUR),
    "escape_cost": (10.0, 220.0),
    "labor_per_hour": (21.36, 35.0),
    "skill_factor": (0.5, 1.0),
    "hit_rate": (0.70, 0.90),
    "false_reject_rate": (0.02, 0.15),
    "reaction": (0.0, 1.0),
}
