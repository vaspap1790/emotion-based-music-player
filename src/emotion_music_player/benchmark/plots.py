"""Charts for the model-selection section of the report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from emotion_music_player.benchmark.runner import BenchmarkReport
from emotion_music_player.emotions import EMOTIONS

COLOURS = ("#257de0", "#f47230", "#00b894")  # colour-blind-safe, fixed per model
INK, SECONDARY_INK, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 200


def style(axes: Axes) -> None:
    """Give a chart the look shared by all report charts."""
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(BASELINE)
    axes.tick_params(colors=SECONDARY_INK, length=0)
    axes.xaxis.label.set_color(SECONDARY_INK)
    axes.yaxis.label.set_color(SECONDARY_INK)
    axes.set_axisbelow(True)


def plot_tradeoff(report: BenchmarkReport, output: Path) -> None:
    """Accuracy against latency: the best model sits towards the top left."""
    figure, axes = plt.subplots(figsize=(6.4, 3.6))
    slowest = max(result.latency.median_ms for result in report.results)
    best_fast = max(
        (r.quality.accuracy * 100 for r in report.results if r.latency.median_ms <= slowest / 2),
        default=0.0,
    )
    for result, colour in zip(report.results, COLOURS, strict=True):
        accuracy = result.quality.accuracy * 100
        low, high = (bound * 100 for bound in result.quality.accuracy_ci95)
        x = result.latency.median_ms
        axes.errorbar(
            x,
            accuracy,
            yerr=[[accuracy - low], [high - accuracy]],
            fmt="o",
            color=colour,
            markersize=9,
            elinewidth=1.5,
            capsize=3,
        )
        on_right_half = x > slowest / 2
        # Fast models sit close together, so labels go above the better one and below the other.
        lift = 0 if on_right_half else (14 if accuracy == best_fast else -14)
        axes.annotate(
            f"{result.name}\n{accuracy:.1f}% · {x:.1f} ms · {result.file_size_mb:.0f} MB",
            (x, accuracy), xytext=(-10 if on_right_half else 10, lift), textcoords="offset points",
            ha="right" if on_right_half else "left", va="center", fontsize=8.5, color=INK,
        )  # fmt: skip
    axes.set_xlim(0, slowest * 1.12)
    axes.margins(y=0.25)
    axes.set_xlabel("Median CPU time per face (ms)")
    axes.set_ylabel("Accuracy on FER2013 test (%)")
    axes.set_title("Accuracy vs inference time", color=INK, fontsize=11)
    axes.grid(color=GRID, linewidth=0.8)
    style(axes)
    figure.tight_layout()
    figure.savefig(output, dpi=DPI)
    plt.close(figure)


def plot_f1_per_emotion(report: BenchmarkReport, output: Path) -> None:
    """F1-score of each model for each emotion."""
    figure, axes = plt.subplots(figsize=(7.2, 3.4))
    positions = np.arange(len(EMOTIONS))
    slot = 0.26
    for index, (result, colour) in enumerate(zip(report.results, COLOURS, strict=True)):
        scores = [result.quality.f1_per_emotion[emotion.value] for emotion in EMOTIONS]
        offset = (index - (len(report.results) - 1) / 2) * slot
        axes.bar(positions + offset, scores, width=slot - 0.03, color=colour, label=result.name)
    axes.set_xticks(positions, [emotion.value.capitalize() for emotion in EMOTIONS])
    axes.set_ylim(0, 1)
    axes.set_ylabel("F1-score")
    axes.set_title("F1-score per emotion (FER2013 test)", color=INK, fontsize=11, pad=28)
    axes.legend(
        ncols=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
        fontsize=8.5, labelcolor=INK,
    )  # fmt: skip
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    style(axes)
    figure.tight_layout()
    figure.savefig(output, dpi=DPI)
    plt.close(figure)
