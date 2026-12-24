"""Follow the emotions of one person over time. Only the readings are kept, never the frames."""

import csv
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from emotion_music_player.classifier import EmotionPrediction
from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.playlists import MIN_CONFIDENCE
from emotion_music_player.recognition import FaceEmotion

LONGEST_STEP = 3.0
"""Seconds one reading may cover. A longer silence means that the camera was paused."""
DEFAULT_STEP = 1.0
MAX_MOMENTS = 1800


@dataclass(frozen=True, slots=True)
class Moment:
    """One reading; the prediction is missing when no face was found."""

    second: float
    prediction: EmotionPrediction | None

    @property
    def emotion(self) -> Emotion | None:
        """The emotion, unless there is no face or the reading is too uncertain to count."""
        if self.prediction is None or self.prediction.confidence < MIN_CONFIDENCE:
            return None
        return self.prediction.label


@dataclass(frozen=True, slots=True)
class Stretch:
    """A period during which the emotion stayed the same."""

    emotion: Emotion
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class Session:
    """All readings since the camera started, oldest first."""

    started: float = 0.0
    moments: tuple[Moment, ...] = ()

    @property
    def is_full(self) -> bool:
        """Whether the session reached its longest length."""
        return len(self.moments) >= MAX_MOMENTS

    @property
    def duration(self) -> float:
        """The length in seconds, including the last reading."""
        return self.moments[-1].second + DEFAULT_STEP if self.moments else 0.0

    @property
    def counts(self) -> dict[Emotion, int]:
        """How many clear readings each emotion has."""
        found = Counter(moment.emotion for moment in self.moments)
        return {emotion: found[emotion] for emotion in EMOTIONS}

    @property
    def shares(self) -> dict[Emotion, float]:
        """The share of the clear readings that belongs to each emotion."""
        counts = self.counts
        total = sum(counts.values())
        return {emotion: count / total if total else 0.0 for emotion, count in counts.items()}

    @property
    def unclear(self) -> int:
        """How many readings had no face or no clear emotion."""
        return len(self.moments) - sum(self.counts.values())

    @property
    def changes(self) -> int:
        """How many times one clear emotion was followed by a different one."""
        clear = [moment.emotion for moment in self.moments if moment.emotion]
        return sum(before is not after for before, after in pairwise(clear))

    def observe(self, faces: Sequence[FaceEmotion], now: float) -> "Session":
        """Add a reading of the largest face, taken at the clock time ``now`` in seconds."""
        if self.is_full:
            return self
        started = self.started if self.moments else now
        prediction = faces[0].prediction if faces else None
        return Session(started, (*self.moments, Moment(now - started, prediction)))

    def stretches(self) -> tuple[Stretch, ...]:
        """Join neighbouring readings of the same emotion."""
        joined: list[Stretch] = []
        for index, moment in enumerate(self.moments):
            if moment.emotion is None:
                continue
            following = (
                self.moments[index + 1].second
                if index + 1 < len(self.moments)
                else moment.second + DEFAULT_STEP
            )
            is_paused = following - moment.second > LONGEST_STEP
            end = moment.second + DEFAULT_STEP if is_paused else following
            last = joined[-1] if joined else None
            if last and last.emotion is moment.emotion and last.end == moment.second:
                joined[-1] = Stretch(last.emotion, last.start, end)
            else:
                joined.append(Stretch(moment.emotion, moment.second, end))
        return tuple(joined)


def save_session(session: Session, path: Path) -> None:
    """Write one line per reading: the second and the score of every emotion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["second", *(emotion.value for emotion in EMOTIONS)])
        for moment in session.moments:
            scores = moment.prediction.scores if moment.prediction else {}
            writer.writerow(
                [
                    f"{moment.second:.2f}",
                    *(f"{scores[e]:.4f}" if e in scores else "" for e in EMOTIONS),
                ]
            )


def load_session(path: Path) -> Session:
    """Read a saved session."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = {"second", *(e.value for e in EMOTIONS)} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} is not a saved session")
        return Session(
            moments=tuple(
                Moment(
                    float(row["second"]),
                    EmotionPrediction({e: float(row[e.value]) for e in EMOTIONS})
                    if row[EMOTIONS[0].value]
                    else None,
                )
                for row in reader
            )
        )
