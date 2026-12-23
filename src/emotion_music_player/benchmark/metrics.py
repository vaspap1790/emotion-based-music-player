"""Metrics that summarise how well and how fast a classifier works."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from emotion_music_player.emotions import EMOTIONS, Emotion


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    """Recognition quality on a labelled test set."""

    accuracy: float
    accuracy_ci95: tuple[float, float]
    macro_f1: float
    f1_per_emotion: dict[str, float]


@dataclass(frozen=True, slots=True)
class LatencyMetrics:
    """Time needed to classify one face, in milliseconds."""

    median_ms: float
    p95_ms: float


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return the Wilson score confidence interval of a proportion."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Need 0 <= successes <= total and total > 0")
    proportion = successes / total
    denominator = 1 + z**2 / total
    centre = (proportion + z**2 / (2 * total)) / denominator
    margin = (
        z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    )
    return centre - margin, centre + margin


def quality(truth: Sequence[Emotion], predicted: Sequence[Emotion]) -> QualityMetrics:
    """Compare predictions with the annotated labels."""
    if not truth or len(truth) != len(predicted):
        raise ValueError("truth and predicted must be non-empty and equally long")
    labels = [emotion.value for emotion in EMOTIONS]
    expected = [emotion.value for emotion in truth]
    actual = [emotion.value for emotion in predicted]
    correct = int(accuracy_score(expected, actual, normalize=False))
    per_class = f1_score(expected, actual, labels=labels, average=None, zero_division=0)
    return QualityMetrics(
        accuracy=correct / len(truth),
        accuracy_ci95=wilson_interval(correct, len(truth)),
        macro_f1=float(np.mean(per_class)),
        f1_per_emotion=dict(zip(labels, (float(value) for value in per_class), strict=True)),
    )


def latency(samples_ms: Sequence[float]) -> LatencyMetrics:
    """Summarise individual timings; the median resists background activity."""
    if not samples_ms:
        raise ValueError("Need at least one timing")
    return LatencyMetrics(
        median_ms=float(np.median(samples_ms)), p95_ms=float(np.percentile(samples_ms, 95))
    )
