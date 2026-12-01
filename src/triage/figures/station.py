"""Fig. 1: inspection station with three actions."""

from itertools import pairwise
from typing import Any, NamedTuple

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from triage.figures import style

# layout in cm
WIDTH, HEIGHT = style.COLUMN_WIDTH, 2.35
MIDDLE = HEIGHT / 2
BLOCK_EDGES = (0.0, 1.10, 2.36, 3.66)
TIP = 0.18
REJECT_TOP, ACCEPT_BOTTOM = 0.58, 1.77
TEXT_LEFT, TEXT_RIGHT = 3.97, 8.15
LINE_PITCH = 0.33

BLOCKS = ("camera\nimage", "calibrated\nclassifier", "defect\nprobability\n$p$")
NOTES = ("hit rate $h$, false-reject rate $f$", "both depend on which parts are referred")


class Lane(NamedTuple):
    action: str
    bottom: float
    top: float
    title: str
    condition: str
    notes: tuple[str, ...] = ()


LANES = (
    Lane("accept", ACCEPT_BOTTOM, HEIGHT, "accept", r"$p \leq t_A$"),
    Lane("refer", REJECT_TOP, ACCEPT_BOTTOM, "refer to inspector", r"$t_A < p < t_R$", NOTES),
    Lane("reject", 0.0, REJECT_TOP, "reject", r"$p \geq t_R$"),
)


def draw() -> Figure:
    fig = style.new_figure(HEIGHT)
    ax = style.add_axes(fig, 0, 0, WIDTH, HEIGHT)
    ax.set_axis_off()
    ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
    for text, (left, right) in zip(BLOCKS, pairwise(BLOCK_EDGES), strict=True):
        _draw_block(ax, text, left, right)
    for lane in LANES:
        _draw_lane(ax, lane)
    return fig


def _draw_block(ax: Axes, text: str, left: float, right: float) -> None:
    """Block whose tip sits in the notch of the next block or of the lanes."""
    notch, tip = left + (TIP if left else 0), right + TIP
    outline = [(left, 0), (right, 0), (tip, MIDDLE), (right, HEIGHT), (left, HEIGHT)]
    _fill(ax, [*outline, (notch, MIDDLE)], style.NEUTRAL)
    _write(ax, (notch + tip) / 2, MIDDLE, text, ha="center", size=style.LARGE)


def _draw_lane(ax: Axes, lane: Lane) -> None:
    def notch(y: float) -> float:
        return BLOCK_EDGES[-1] + TIP * (1 - abs(y - MIDDLE) / MIDDLE)

    outline = [
        (notch(lane.top), lane.top),
        (WIDTH, lane.top),
        (WIDTH, lane.bottom),
        (notch(lane.bottom), lane.bottom),
    ]
    if lane.bottom < MIDDLE < lane.top:
        outline.append((notch(MIDDLE), MIDDLE))
    _fill(ax, outline, style.ZONE_COLORS[lane.action])

    y = (lane.bottom + lane.top + LINE_PITCH * len(lane.notes)) / 2
    _write(ax, TEXT_LEFT, y, lane.title, size=style.LARGE)
    _write(ax, TEXT_RIGHT, y, lane.condition, ha="right")
    for i, note in enumerate(lane.notes, start=1):
        _write(ax, TEXT_LEFT, y - i * LINE_PITCH, note)


def _fill(ax: Axes, outline: list[tuple[float, float]], color: str) -> None:
    ax.fill(*zip(*outline, strict=True), facecolor=color, edgecolor="white", linewidth=0.8)


def _write(ax: Axes, x: float, y: float, text: str, **kwargs: Any) -> None:
    ax.text(x, y, text, va="center", linespacing=1.08, **kwargs)
