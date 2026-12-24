"""Run the player's models over the evaluation data and save every prediction."""

import csv
import multiprocessing
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from emotion_music_player.benchmark.dataset import FER2013_TEST, load_faces
from emotion_music_player.classifier import EmotionPrediction
from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.evaluation.datasets import (
    Clip,
    Intensity,
    clip_directory,
    clip_files,
    human_score,
    load_ages,
    load_conditions,
    load_human_votes,
    read_frames,
)
from emotion_music_player.models import VIT
from emotion_music_player.preprocessing import Image
from emotion_music_player.recognition import EmotionRecognizer, create_recognizer

FRAME_POSITIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
MIDDLE = FRAME_POSITIONS.index(0.5)


@dataclass(frozen=True, slots=True)
class FaceRecord:
    """The prediction for one FER2013 face and the conditions it was seen under."""

    index: int
    truth: Emotion
    predicted: Emotion
    covered: bool
    turned_30: bool
    turned_45: bool
    brightness: float


@dataclass(frozen=True, slots=True)
class ClipRecord:
    """The predictions for one CREMA-D clip. ``None`` means that no face was found."""

    name: str
    actor: int
    age: int
    intensity: Intensity
    truth: Emotion
    one_frame: Emotion | None
    five_frames: Emotion | None
    human_score: float


def average(predictions: Sequence[EmotionPrediction]) -> EmotionPrediction | None:
    """Average the scores of several frames, which smooths out short-lived errors."""
    if not predictions:
        return None
    return EmotionPrediction(
        {e: float(np.mean([p.scores[e] for p in predictions])) for e in EMOTIONS}
    )


def recognise_clip(
    recognizer: EmotionRecognizer, frames: Sequence[Image]
) -> tuple[Emotion | None, Emotion | None]:
    """Return the emotion of the middle frame and that of all frames together."""
    faces = [next(iter(recognizer.recognize(frame)), None) for frame in frames]
    middle = faces[MIDDLE]
    together = average([face.prediction for face in faces if face is not None])
    return middle.label if middle else None, together.label if together else None


def _predict_faces(models_dir: Path, data_dir: Path, shard: int, shards: int) -> list[FaceRecord]:
    classifier = VIT.load(models_dir, threads=1)
    faces = load_faces(data_dir / FER2013_TEST.filename)
    conditions = load_conditions(data_dir)
    if len(faces) != len(conditions):
        raise ValueError("The FER2013 faces and their conditions do not match")
    records = []
    for index in range(shard, len(faces), shards):
        face, condition = faces[index], conditions[index]
        records.append(
            FaceRecord(
                index=index,
                truth=face.emotion,
                predicted=classifier.classify(face.image).label,
                brightness=round(float(face.image.mean()), 1),
                **asdict(condition),
            )
        )
    return records


def _predict_clips(models_dir: Path, data_dir: Path, shard: int, shards: int) -> list[ClipRecord]:
    recognizer = create_recognizer(models_dir, threads=1)
    ages, votes = load_ages(data_dir), load_human_votes(data_dir)
    records = []
    for remote in clip_files()[shard::shards]:
        clip = Clip.from_name(Path(remote.filename).stem)
        frames = read_frames(clip_directory(data_dir) / remote.filename, FRAME_POSITIONS)
        one_frame, five_frames = recognise_clip(recognizer, frames)
        records.append(
            ClipRecord(
                name=clip.name,
                actor=clip.actor,
                age=ages[clip.actor],
                intensity=clip.intensity,
                truth=clip.emotion,
                one_frame=one_frame,
                five_frames=five_frames,
                human_score=round(human_score(votes[clip.name], clip.emotion), 3),
            )
        )
    return records


def run(
    models_dir: Path, data_dir: Path, workers: int
) -> tuple[tuple[FaceRecord, ...], tuple[ClipRecord, ...]]:
    """Predict every face and clip, sharing the work between processes."""
    tasks = [(models_dir, data_dir, shard, workers) for shard in range(workers)]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        faces = [r for part in pool.starmap(_predict_faces, tasks, chunksize=1) for r in part]
        clips = [r for part in pool.starmap(_predict_clips, tasks, chunksize=1) for r in part]
    return (
        tuple(sorted(faces, key=lambda record: record.index)),
        tuple(sorted(clips, key=lambda record: record.name)),
    )


def save_records(records: Sequence[FaceRecord] | Sequence[ClipRecord], path: Path) -> None:
    """Write one line per prediction."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, [field.name for field in fields(records[0])], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def _rows(path: Path) -> Iterable[Mapping[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def load_face_records(path: Path) -> tuple[FaceRecord, ...]:
    """Read the face predictions of an earlier run."""
    return tuple(
        FaceRecord(
            index=int(row["index"]),
            truth=Emotion(row["truth"]),
            predicted=Emotion(row["predicted"]),
            covered=row["covered"] == "True",
            turned_30=row["turned_30"] == "True",
            turned_45=row["turned_45"] == "True",
            brightness=float(row["brightness"]),
        )
        for row in _rows(path)
    )


def load_clip_records(path: Path) -> tuple[ClipRecord, ...]:
    """Read the clip predictions of an earlier run."""
    return tuple(
        ClipRecord(
            name=row["name"],
            actor=int(row["actor"]),
            age=int(row["age"]),
            intensity=Intensity(row["intensity"]),
            truth=Emotion(row["truth"]),
            one_frame=Emotion(row["one_frame"]) if row["one_frame"] else None,
            five_frames=Emotion(row["five_frames"]) if row["five_frames"] else None,
            human_score=float(row["human_score"]),
        )
        for row in _rows(path)
    )
