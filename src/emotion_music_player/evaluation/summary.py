"""Turn single predictions into the accuracies shown in the report."""

from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from emotion_music_player.emotions import Emotion
from emotion_music_player.evaluation.datasets import CLIP_EMOTIONS, Intensity
from emotion_music_player.evaluation.runner import ClipRecord, FaceRecord

RESAMPLES = 2000
SEED = 0
NO_FACE = "no face"

CLEAR = "uncovered, facing camera"
BRIGHT, DARK = "brightest quarter", "darkest quarter"
COMPARISONS = (
    (CLEAR, "partly covered"),
    (CLEAR, "turned 30° or more"),
    (CLEAR, "turned 45° or more"),
    (BRIGHT, DARK),
)

AGE_GROUPS: Mapping[str, Callable[[int], bool]] = {
    "20-29": lambda age: age < 30,
    "30-49": lambda age: 30 <= age < 50,
    "50-74": lambda age: age >= 50,
}


@dataclass(frozen=True, slots=True)
class Accuracy:
    """The share of right answers in a group, with its 95% confidence interval."""

    count: int
    value: float
    low: float
    high: float


def accuracy(scores: Sequence[float], people: Sequence[Hashable] | None = None) -> Accuracy:
    """Average the scores and bootstrap the interval.

    Clips of one actor resemble each other, so ``people`` makes the bootstrap draw whole
    people instead of single clips. Otherwise the interval would be too narrow.
    """
    if not scores:
        raise ValueError("Need at least one score")
    owners = people if people is not None else range(len(scores))
    groups: dict[Hashable, list[float]] = {}
    for owner, score in zip(owners, scores, strict=True):
        groups.setdefault(owner, []).append(score)
    sums = np.array([sum(group) for group in groups.values()])
    sizes = np.array([len(group) for group in groups.values()])
    drawn = np.random.default_rng(SEED).integers(len(sums), size=(RESAMPLES, len(sums)))
    means = sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Accuracy(len(scores), float(np.mean(scores)), float(low), float(high))


@dataclass(frozen=True, slots=True)
class Gap:
    """How much more accurate one group is than another, with its 95% confidence interval."""

    value: float
    low: float
    high: float


def _face_groups(records: Sequence[FaceRecord]) -> dict[str, list[FaceRecord]]:
    dark, bright = np.percentile([record.brightness for record in records], [25, 75])
    belongs: dict[str, Callable[[FaceRecord], bool]] = {
        "all": lambda r: True,
        CLEAR: lambda r: not (r.covered or r.turned_30 or r.turned_45),
        "partly covered": lambda r: r.covered,
        "turned 30° or more": lambda r: r.turned_30,
        "turned 45° or more": lambda r: r.turned_45,
        BRIGHT: lambda r: r.brightness >= bright,
        DARK: lambda r: r.brightness <= dark,
    }
    return {name: [r for r in records if fits(r)] for name, fits in belongs.items()}


def summarise_faces(records: Sequence[FaceRecord]) -> dict[str, Accuracy]:
    """Compare FER2013 faces seen under different conditions."""
    return {
        name: accuracy([float(r.predicted is r.truth) for r in group])
        for name, group in _face_groups(records).items()
    }


def _with_common_mix(
    group: Sequence[FaceRecord], mix: Mapping[Emotion, float], generator: np.random.Generator
) -> tuple[float, NDArray[np.float64]]:
    """Return the accuracy the group would have with the given emotions, and its resamples."""
    value, resampled = 0.0, np.zeros(RESAMPLES)
    for emotion, weight in mix.items():
        right = [r.predicted is emotion for r in group if r.truth is emotion]
        if not right:
            raise ValueError(f"The group has no {emotion.value} face")
        share = sum(right) / len(right)
        value += weight * share
        resampled += weight * generator.binomial(len(right), share, RESAMPLES) / len(right)
    return value, resampled


def compare_faces(records: Sequence[FaceRecord]) -> dict[str, Gap]:
    """Compare conditions as if every group showed the same mix of emotions.

    Bright faces are surprised more often than dark ones, and surprise is easy to read. A plain
    comparison would therefore blame the light for a difference that the emotions cause.
    """
    counts = Counter(record.truth for record in records)
    mix = {emotion: count / len(records) for emotion, count in counts.items()}
    generator = np.random.default_rng(SEED)
    results = {
        name: _with_common_mix(group, mix, generator)
        for name, group in _face_groups(records).items()
    }
    gaps = {}
    for better, worse in COMPARISONS:
        (value, resampled), (other_value, other_resampled) = results[better], results[worse]
        low, high = np.percentile(resampled - other_resampled, [2.5, 97.5])
        gaps[f"{better} - {worse}"] = Gap(value - other_value, float(low), float(high))
    return gaps


def _clip_accuracy(records: Sequence[ClipRecord], score: Callable[[ClipRecord], float]) -> Accuracy:
    return accuracy([score(r) for r in records], [r.actor for r in records])


def one_frame_score(record: ClipRecord) -> float:
    """Score the answer from the middle frame."""
    return float(record.one_frame is record.truth)


def five_frame_score(record: ClipRecord) -> float:
    """Score the answer from five frames together."""
    return float(record.five_frames is record.truth)


def summarise_clips(records: Sequence[ClipRecord]) -> dict[str, dict[str, Accuracy]]:
    """Compare CREMA-D clips by answer, intensity, age and emotion."""
    summary = {
        "method": {
            "one frame": _clip_accuracy(records, one_frame_score),
            "five frames": _clip_accuracy(records, five_frame_score),
            "people": _clip_accuracy(records, lambda r: r.human_score),
        }
    }
    groups: dict[str, dict[str, list[ClipRecord]]] = {
        "intensity": {
            level.name.lower(): [r for r in records if r.intensity is level] for level in Intensity
        },
        "age": {name: [r for r in records if fits(r.age)] for name, fits in AGE_GROUPS.items()},
        "emotion": {
            emotion.value: [r for r in records if r.truth is emotion]
            for emotion in CLIP_EMOTIONS.values()
        },
    }
    for name, group in groups.items():
        summary[name] = {k: _clip_accuracy(v, one_frame_score) for k, v in group.items()}
        summary[f"{name}, people"] = {
            k: _clip_accuracy(v, lambda r: r.human_score) for k, v in group.items()
        }
    return summary


def confusion(records: Sequence[ClipRecord]) -> dict[str, dict[str, float]]:
    """Return, for each acted emotion, the share of clips read as each emotion."""
    table: dict[str, dict[str, float]] = {}
    for truth in CLIP_EMOTIONS.values():
        answers = [
            r.one_frame.value if r.one_frame else NO_FACE for r in records if r.truth is truth
        ]
        table[truth.value] = {
            answer: answers.count(answer) / len(answers) for answer in sorted(set(answers))
        }
    return table
