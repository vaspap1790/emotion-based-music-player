import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from emotion_music_player.benchmark.candidates import CANDIDATES
from emotion_music_player.benchmark.cli import build_parser, clean, main
from emotion_music_player.benchmark.dataset import FER2013_TEST, decode_image, load_faces
from emotion_music_player.benchmark.metrics import latency, quality, wilson_interval
from emotion_music_player.benchmark.runner import (
    BenchmarkConfig,
    BenchmarkReport,
    CandidateResult,
    time_classifier,
)
from emotion_music_player.emotions import EMOTIONS, Emotion


def test_quality_counts_correct_answers_and_scores_each_emotion() -> None:
    truth = [Emotion.HAPPY, Emotion.HAPPY, Emotion.SAD, Emotion.SAD]
    predicted = [Emotion.HAPPY, Emotion.HAPPY, Emotion.SAD, Emotion.HAPPY]
    result = quality(truth, predicted)

    assert result.accuracy == 0.75
    assert result.f1_per_emotion["happy"] == pytest.approx(0.8)
    assert result.f1_per_emotion["sad"] == pytest.approx(2 / 3)
    assert result.macro_f1 == pytest.approx((0.8 + 2 / 3) / 7)
    assert result.accuracy_ci95[0] < 0.75 < result.accuracy_ci95[1]


def test_quality_rejects_mismatched_input() -> None:
    with pytest.raises(ValueError, match="equally long"):
        quality([Emotion.HAPPY], [])


def test_wilson_interval_matches_a_published_example() -> None:
    # Newcombe (1998), 81 successes out of 263.
    assert wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)


def test_wilson_interval_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(5, 4)


def test_latency_summary_and_empty_input() -> None:
    assert latency([1.0, 2.0, 30.0]).median_ms == 2.0
    with pytest.raises(ValueError, match="at least one"):
        latency([])


def test_timing_needs_faces() -> None:
    with pytest.raises(ValueError, match="at least one face"):
        time_classifier(None, [], 1, 1)  # type: ignore[arg-type]


def test_every_candidate_declares_the_seven_emotions() -> None:
    for candidate in CANDIDATES:
        assert {label for label in candidate.native_labels if label} == set(EMOTIONS)
        assert len(candidate.file.sha256) == 64


def test_dataset_round_trip(tmp_path: Path) -> None:
    encoded = cv2.imencode(".png", np.full((48, 48), 7, dtype=np.uint8))[1].tobytes()
    path = tmp_path / "faces.parquet"
    pq.write_table(
        pa.table({"label": [3, 6], "image": [{"bytes": encoded, "path": None}] * 2}), path
    )
    faces = load_faces(path)
    assert [face.emotion for face in faces] == [Emotion.HAPPY, Emotion.NEUTRAL]
    assert faces[0].image.shape == (48, 48, 3)


def test_undecodable_image_is_reported() -> None:
    with pytest.raises(ValueError, match="cannot be decoded"):
        decode_image(b"not an image")


def test_clean_keeps_only_the_requested_model(tmp_path: Path) -> None:
    config = BenchmarkConfig(models_dir=tmp_path, data_dir=tmp_path)
    for name in [FER2013_TEST.filename, *(c.file.filename for c in CANDIDATES), "other.txt"]:
        (tmp_path / name).touch()
    clean(config, keep=["EmotiEffNet-B0"])
    assert {path.name for path in tmp_path.iterdir()} == {"enet_b0_8_best_vgaf.onnx", "other.txt"}


def test_plot_redraws_charts_from_saved_results(tmp_path: Path) -> None:
    scores = quality(list(EMOTIONS), list(EMOTIONS))
    results = tuple(
        CandidateResult(candidate.name, scores, latency([10.0 * (index + 1)]), 100.0, 16.0)
        for index, candidate in enumerate(CANDIDATES)
    )
    report = BenchmarkReport(7, 4, "test", "1.0", results)
    (tmp_path / "results.json").write_text(json.dumps(asdict(report)))

    assert BenchmarkReport.from_dict(json.loads(json.dumps(asdict(report)))) == report
    assert main(["plot", "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "tradeoff.png").stat().st_size > 0
    assert (tmp_path / "f1_per_emotion.png").stat().st_size > 0


def test_plot_without_results_fails_cleanly(tmp_path: Path) -> None:
    assert main(["plot", "--output-dir", str(tmp_path)]) == 1


def test_cli_rejects_unknown_model() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["clean", "--keep", "unknown"])
