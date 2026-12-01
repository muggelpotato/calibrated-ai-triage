"""Fig. 4: escapes, false rejects and inspector hours per 10,000 parts."""

from matplotlib.figure import Figure

from triage.figures import style
from triage.parameters import BASE_PREVALENCE
from triage.tables import read_table

POLICIES = {
    "manual_inspection": ("100% manual\ninspection\n(inspector model)", style.MANUAL_INSPECTION),
    "ai_only": ("AI only", style.AI_ONLY),
    "triage": ("triage", style.TRIAGE),
}
PANELS = {
    "escapes_per_10k": "escapes",
    "false_rejects_per_10k": "false rejects",
    "inspector_hours_per_10k": "inspector hours",
}
ROWS = (2, 1, 0)
LABEL_ROWS = (2.25, 1, 0)  # the label with three lines stands clear of the next one

# layout in cm
LEFT, GAP, WIDTH = 1.9, 0.3, 5.65 / 3


def draw() -> Figure:
    outcomes = read_table("policy_comparison")["policies"]["ksdd2"][str(BASE_PREVALENCE)]
    labels, colors = zip(*POLICIES.values(), strict=True)
    fig = style.new_figure(2.35)
    for i, (key, title) in enumerate(PANELS.items()):
        ax = style.add_axes(fig, LEFT + i * (WIDTH + GAP), 0.12, WIDTH, 1.75)
        values = [outcomes[policy][key] for policy in POLICIES]
        bars = ax.barh(ROWS, values, height=0.56, color=colors)
        ax.bar_label(bars, fmt=_format, padding=1.62)
        ax.set(xlim=(0, 1.32 * max(values)), ylim=(-0.55, 2.55), xticks=[], yticks=[])
        ax.set_title(title, pad=3)
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    first = fig.axes[0]
    first.set_yticks(LABEL_ROWS, labels)
    first.tick_params(axis="y", length=0, pad=3)
    first.get_yticklabels()[0].set_linespacing(1)
    return fig


def _format(value: float) -> str:
    """One decimal below 10, but a plain 0 for exactly zero."""
    if value == 0:
        return "0"
    return f"{value:.1f}" if value < 10 else f"{value:.0f}"
