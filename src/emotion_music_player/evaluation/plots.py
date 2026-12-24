"""Charts for the model-evaluation section of the report."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb

from emotion_music_player.benchmark.plots import COLOURS, DPI, GRID, INK, SECONDARY_INK, style
from emotion_music_player.emotions import EMOTIONS
from emotion_music_player.evaluation.photos import PhotoResult
from emotion_music_player.evaluation.summary import NO_FACE, Accuracy
from emotion_music_player.palette import EMOTION_COLOURS
from emotion_music_player.preprocessing import Image
from emotion_music_player.session import Session

PLAYER_COLOUR, PEOPLE_COLOUR = COLOURS[0], COLOURS[1]
RIGHT_COLOUR, WRONG_COLOUR = "#00775f", "#b3261e"
PHOTOS_PER_ROW = 5
VIEW_SIZE = 1.9
"""How much of a photo is shown, as a multiple of the longer side of the face."""


def _bars(
    axes: Axes, positions: np.ndarray, values: list[Accuracy], colour: str, label: str, size: float
) -> None:
    shares = [value.value * 100 for value in values]
    errors = [
        [(value.value - value.low) * 100 for value in values],
        [(value.high - value.value) * 100 for value in values],
    ]
    axes.barh(positions, shares, height=size, color=colour, label=label)
    axes.errorbar(shares, positions, xerr=errors, fmt="none", ecolor=INK, elinewidth=1)
    for position, value in zip(positions, values, strict=True):
        axes.text(
            1.5, position, f"{value.value:.0%}", va="center", color="white", fontsize=8.5,
            fontweight="bold",
        )  # fmt: skip


def _finish(axes: Axes, names: list[str], title: str) -> None:
    axes.set_yticks(np.arange(len(names)), names)
    axes.invert_yaxis()
    axes.set_xlim(0, 100)
    axes.set_xlabel("Correct answers (%)")
    axes.set_title(title, color=INK, fontsize=10)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    style(axes)
    axes.tick_params(axis="y", colors=INK)


def plot_conditions(
    faces: Mapping[str, Accuracy], clips: Mapping[str, Mapping[str, Accuracy]], output: Path
) -> None:
    """Accuracy per condition, next to that of people where it is known."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.7))
    names = [name for name in faces if name != "all"]
    _bars(left, np.arange(len(names)), [faces[n] for n in names], PLAYER_COLOUR, "Moodify", 0.62)
    _finish(left, [name.capitalize() for name in names], "Covering, pose and light (FER2013)")

    rows = [(group, name) for group in ("intensity", "age") for name in clips[group]]
    positions = np.arange(len(rows))
    for offset, suffix, colour, label in (
        (-0.2, "", PLAYER_COLOUR, "Moodify"),
        (0.2, ", people", PEOPLE_COLOUR, "People"),
    ):
        values = [clips[f"{group}{suffix}"][name] for group, name in rows]
        _bars(right, positions + offset, values, colour, label, 0.36)
    labels = [f"{group.capitalize()}: {name}" for group, name in rows]
    _finish(right, labels, "Intensity and age (CREMA-D)")
    handles, legend_labels = right.get_legend_handles_labels()
    figure.legend(
        handles, legend_labels, ncols=2, frameon=False, loc="lower center", fontsize=9,
        labelcolor=INK,
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(output, dpi=DPI)
    plt.close(figure)


def plot_confusion(table: Mapping[str, Mapping[str, float]], output: Path) -> None:
    """What each acted emotion was read as."""
    answers = [emotion.value for emotion in EMOTIONS]
    if any(NO_FACE in row for row in table.values()):
        answers.append(NO_FACE)
    shares = np.array([[row.get(answer, 0.0) for answer in answers] for row in table.values()])
    figure, axes = plt.subplots(figsize=(6.6, 3.3))
    axes.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (row, column), share in np.ndenumerate(shares):
        axes.text(
            column, row, f"{share:.0%}", ha="center", va="center", fontsize=9,
            color="white" if share > 0.55 else INK,
        )  # fmt: skip
    axes.set_xticks(np.arange(len(answers)), [answer.capitalize() for answer in answers])
    axes.set_yticks(np.arange(len(table)), [truth.capitalize() for truth in table])
    axes.set_xlabel("Read by Moodify")
    axes.set_ylabel("Acted emotion")
    axes.set_title("What each emotion was read as (CREMA-D)", color=INK, fontsize=11)
    axes.spines[:].set_visible(False)
    axes.tick_params(colors=SECONDARY_INK, length=0)
    figure.tight_layout()
    figure.savefig(output, dpi=DPI)
    plt.close(figure)


def crop_around_face(result: PhotoResult) -> Image:
    """Cut a square around the largest face, so that faces look equally big side by side."""
    image = result.annotated
    height, width = image.shape[:2]
    if not result.faces:
        return image
    box = result.faces[0].box
    side = min(round(max(box.width, box.height) * VIEW_SIZE), height, width)
    left = min(max(0, box.x + (box.width - side) // 2), width - side)
    top = min(max(0, box.y + (box.height - side) // 2), height - side)
    return image[top : top + side, left : left + side]


def plot_photos(results: Sequence[PhotoResult], output: Path) -> None:
    """Every annotated photo with the expected and the recognised emotion."""
    rows = -(-len(results) // PHOTOS_PER_ROW)
    figure, grid = plt.subplots(
        rows, PHOTOS_PER_ROW, figsize=(8.4, 2.15 * rows), squeeze=False, layout="constrained"
    )
    for axes in grid.flat:
        axes.axis("off")
    for axes, result in zip(grid.flat, results, strict=False):
        axes.imshow(cv2.cvtColor(crop_around_face(result), cv2.COLOR_BGR2RGB))
        _, _, condition = result.name.partition("_")
        details = f" ({condition.replace('-', ' ')})" if condition else ""
        axes.set_title(f"{result.truth.value}{details}", color=INK, fontsize=9.5, pad=3)
        face = result.faces[0] if result.faces else None
        answer = f"{face.label.value} {face.confidence:.0%}" if face else NO_FACE
        axes.text(
            0.5, -0.03, f"{'✓' if result.is_correct else '✗'} {answer}", transform=axes.transAxes,
            ha="center", va="top", fontsize=9.5, fontweight="bold",
            color=RIGHT_COLOUR if result.is_correct else WRONG_COLOUR,
        )  # fmt: skip
    figure.savefig(output, dpi=DPI)
    plt.close(figure)


def plot_session(session: Session, output: Path) -> None:
    """One track per emotion over time, next to the number of readings of each emotion."""
    figure, (tracks, totals) = plt.subplots(
        1, 2, figsize=(8.4, 3.3), sharey=True, width_ratios=(3, 1), layout="constrained"
    )
    rows = np.arange(len(EMOTIONS))
    for row, emotion in zip(rows, EMOTIONS, strict=True):
        bars = [(s.start, s.end - s.start) for s in session.stretches() if s.emotion is emotion]
        colour = _on_paper(EMOTION_COLOURS[emotion])
        tracks.broken_barh(bars, (row - 0.36, 0.72), facecolors=colour)
        count, share = session.counts[emotion], session.shares[emotion]
        totals.barh(row, count, height=0.72, color=colour)
        totals.annotate(
            f"{count} ({share:.0%})", (count, row), xytext=(4, 0), textcoords="offset points",
            va="center", fontsize=8.5, color=INK,
        )  # fmt: skip
    tracks.set_yticks(rows, [emotion.value.capitalize() for emotion in EMOTIONS])
    tracks.set_ylim(len(EMOTIONS) - 0.5, -0.5)
    tracks.set_xlim(0, max(session.duration, 1.0))
    tracks.set_xlabel("Time (seconds)")
    tracks.set_title("Emotion over time", color=INK, fontsize=10)
    tracks.grid(axis="x", color=GRID, linewidth=0.8)
    totals.set_xlim(0, max(1, *session.counts.values()) * 1.6)
    totals.set_xlabel("Readings")
    totals.set_title("Total", color=INK, fontsize=10)
    for axes in (tracks, totals):
        style(axes)
    tracks.tick_params(axis="y", colors=INK)
    figure.savefig(output, dpi=DPI)
    plt.close(figure)


def _on_paper(colour: str) -> tuple[float, ...]:
    """Darken a colour made for the dark panel of the page, so that it shows on white."""
    return tuple(part * 0.8 for part in to_rgb(colour))
