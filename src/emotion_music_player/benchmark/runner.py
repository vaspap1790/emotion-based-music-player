"""Measure every candidate under identical conditions."""

import multiprocessing
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import onnxruntime
import psutil

from emotion_music_player.benchmark.candidates import CANDIDATES
from emotion_music_player.benchmark.dataset import FER2013_TEST, LabelledFace, load_faces
from emotion_music_player.benchmark.metrics import (
    LatencyMetrics,
    QualityMetrics,
    latency,
    quality,
)
from emotion_music_player.classifier import EmotionClassifier
from emotion_music_player.emotions import Emotion

BYTES_PER_MB = 1_000_000


def default_workers() -> int:
    """Use most CPU cores, leaving two free so the computer stays responsive."""
    return max(1, (os.cpu_count() or 1) - 2)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Settings shared by all candidates."""

    models_dir: Path
    data_dir: Path
    threads: int = 4
    warmup_runs: int = 20
    timed_runs: int = 300
    workers: int = field(default_factory=default_workers)


@dataclass(frozen=True, slots=True)
class CandidateResult:
    """Everything measured for one model."""

    name: str
    quality: QualityMetrics
    latency: LatencyMetrics
    memory_mb: float
    file_size_mb: float


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Results plus the conditions needed to interpret them."""

    test_images: int
    threads: int
    machine: str
    onnxruntime_version: str
    results: tuple[CandidateResult, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Rebuild a report from the JSON written by a previous run."""
        results = tuple(
            CandidateResult(
                **{
                    **result,
                    "quality": QualityMetrics(
                        **{
                            **result["quality"],
                            "accuracy_ci95": tuple(result["quality"]["accuracy_ci95"]),
                        }
                    ),
                    "latency": LatencyMetrics(**result["latency"]),
                }
            )
            for result in data["results"]
        )
        return cls(**{**data, "results": results})


def time_classifier(
    classifier: EmotionClassifier, faces: Sequence[LabelledFace], warmup_runs: int, timed_runs: int
) -> list[float]:
    """Time single-face classification, preprocessing included, in milliseconds."""
    if not faces:
        raise ValueError("Need at least one face to time")
    for index in range(warmup_runs):
        classifier.classify(faces[index % len(faces)].image)
    samples = []
    for index in range(timed_runs):
        image = faces[index % len(faces)].image
        start = time.perf_counter()
        classifier.classify(image)
        samples.append((time.perf_counter() - start) * 1000)
    return samples


def measure_speed(index: int, config: BenchmarkConfig) -> tuple[LatencyMetrics, float]:
    """Return the latency and the memory (MB) used by one candidate."""
    faces = load_faces(config.data_dir / FER2013_TEST.filename)
    process = psutil.Process()
    memory_before = process.memory_info().rss
    classifier = CANDIDATES[index].load(config.models_dir, config.threads)
    timings = time_classifier(classifier, faces, config.warmup_runs, config.timed_runs)
    memory_used = process.memory_info().rss - memory_before
    return latency(timings), memory_used / BYTES_PER_MB


def predict_shard(
    index: int, config: BenchmarkConfig, shard: int, shards: int
) -> list[tuple[Emotion, Emotion]]:
    """Return (truth, prediction) for every ``shards``-th face, starting at ``shard``."""
    faces = load_faces(config.data_dir / FER2013_TEST.filename)[shard::shards]
    classifier = CANDIDATES[index].load(config.models_dir, threads=1)
    return [(face.emotion, classifier.classify(face.image).label) for face in faces]


def run_benchmark(config: BenchmarkConfig) -> BenchmarkReport:
    """Measure all candidates.

    Speed and memory come first, one model at a time and each in a fresh process, so
    nothing competes for the CPU and no model's memory is counted against another.
    Accuracy does not depend on timing, so it is then computed in parallel.
    """
    context = multiprocessing.get_context("spawn")
    speeds = []
    for index in range(len(CANDIDATES)):
        with context.Pool(processes=1) as pool:
            speeds.append(pool.apply(measure_speed, (index, config)))

    tasks = [
        (index, config, shard, config.workers)
        for index in range(len(CANDIDATES))
        for shard in range(config.workers)
    ]
    with context.Pool(processes=config.workers) as pool:
        shards = pool.starmap(predict_shard, tasks, chunksize=1)

    results = []
    pairs: list[tuple[Emotion, Emotion]] = []
    for index, (candidate, (speed, memory_mb)) in enumerate(zip(CANDIDATES, speeds, strict=True)):
        own_shards = shards[index * config.workers : (index + 1) * config.workers]
        pairs = [pair for shard in own_shards for pair in shard]
        model_path = config.models_dir / candidate.file.filename
        results.append(
            CandidateResult(
                name=candidate.name,
                quality=quality([truth for truth, _ in pairs], [guess for _, guess in pairs]),
                latency=speed,
                memory_mb=memory_mb,
                file_size_mb=model_path.stat().st_size / BYTES_PER_MB,
            )
        )
    return BenchmarkReport(
        test_images=len(pairs),
        threads=config.threads,
        machine=f"{platform.system()} {platform.machine()}",
        onnxruntime_version=onnxruntime.__version__,
        results=tuple(results),
    )
