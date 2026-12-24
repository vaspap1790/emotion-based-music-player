"""Command line entry point: ``emotion-eval {download,run,plot,photos,session,clean}``."""

import argparse
import json
import logging
import shutil
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from emotion_music_player.benchmark.dataset import FER2013_TEST
from emotion_music_player.benchmark.runner import default_workers
from emotion_music_player.downloads import DownloadError
from emotion_music_player.evaluation.datasets import LABEL_FILES, clip_directory, download
from emotion_music_player.evaluation.photos import evaluate_photos, save_annotated
from emotion_music_player.evaluation.plots import (
    plot_conditions,
    plot_confusion,
    plot_photos,
    plot_session,
)
from emotion_music_player.evaluation.runner import (
    load_clip_records,
    load_face_records,
    run,
    save_records,
)
from emotion_music_player.evaluation.summary import (
    compare_faces,
    confusion,
    summarise_clips,
    summarise_faces,
)
from emotion_music_player.recognition import create_recognizer
from emotion_music_player.session import load_session
from emotion_music_player.views import describe_session

logger = logging.getLogger(__name__)

FACES_FILENAME = "faces.csv"
CLIPS_FILENAME = "clips.csv"


def evaluate(models_dir: Path, data_dir: Path, output_dir: Path, workers: int) -> None:
    """Predict every face and clip, then summarise."""
    download(data_dir)
    create_recognizer(models_dir)  # downloads the models once, before the processes start
    faces, clips = run(models_dir, data_dir, workers)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_records(faces, output_dir / FACES_FILENAME)
    save_records(clips, output_dir / CLIPS_FILENAME)
    summarise(output_dir)


def summarise(output_dir: Path) -> None:
    """Compute the accuracies and draw the charts from the saved predictions."""
    face_records = load_face_records(output_dir / FACES_FILENAME)
    faces, gaps = summarise_faces(face_records), compare_faces(face_records)
    clip_records = load_clip_records(output_dir / CLIPS_FILENAME)
    clips, mistakes = summarise_clips(clip_records), confusion(clip_records)
    summary = {
        "faces": {name: asdict(value) for name, value in faces.items()},
        "faces, same mix of emotions": {name: asdict(gap) for name, gap in gaps.items()},
        "clips": {
            group: {name: asdict(value) for name, value in values.items()}
            for group, values in clips.items()
        },
        "confusion": mistakes,
    }
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (output_dir / "results.json").write_text(text, encoding="utf-8")
    plot_conditions(faces, clips, output_dir / "conditions.png")
    plot_confusion(mistakes, output_dir / "confusion.png")
    for name, value in faces.items():
        logger.info("%-26s %.1f%% of %d faces", name, value.value * 100, value.count)
    for name, gap in gaps.items():
        logger.info("%s: %+.1f points", name, gap.value * 100)
    for group, values in clips.items():
        for name, value in values.items():
            logger.info("%-26s %.1f%%", f"{group}: {name}", value.value * 100)


def photos(models_dir: Path, photos_dir: Path, output_dir: Path) -> None:
    """Annotate the example photos."""
    results = evaluate_photos(create_recognizer(models_dir), photos_dir)
    save_annotated(results, output_dir / "photos")
    plot_photos(results, output_dir / "photos.png")
    for result in results:
        seen = ", ".join(f"{face.label.value} {face.confidence:.0%}" for face in result.faces)
        verdict = "right" if result.is_correct else "wrong"
        logger.info("%-20s %s (%s)", result.name, seen or "no face", verdict)


def session(path: Path, output_dir: Path) -> None:
    """Draw the chart of a session saved in the player."""
    readings = load_session(path)
    if not readings.moments:
        raise ValueError(f"{path.name} has no readings")
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_session(readings, output_dir / "session.png")
    shutil.copyfile(path, output_dir / "session.csv")
    logger.info("%s", describe_session(readings))


def clean(data_dir: Path) -> None:
    """Delete the downloaded faces, clips and labels, but no other file."""
    for remote in (FER2013_TEST, *LABEL_FILES):
        (data_dir / remote.filename).unlink(missing_ok=True)
    shutil.rmtree(clip_directory(data_dir), ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(prog="emotion-eval", description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/model_evaluation"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the test faces and clips (about 350 MB)")
    run_parser = commands.add_parser("run", help="predict everything and draw the charts")
    run_parser.add_argument("--workers", type=int, default=default_workers())
    commands.add_parser("plot", help="redo the summary and charts from saved predictions")
    photos_parser = commands.add_parser("photos", help="annotate the example photos")
    photos_parser.add_argument("--photos-dir", type=Path, default=Path("examples/evaluation"))
    session_parser = commands.add_parser("session", help="draw the chart of a saved session")
    session_parser.add_argument("file", type=Path)
    session_parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/emotion_distribution")
    )
    commands.add_parser("clean", help="delete the downloaded test data")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line tool and return its exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    options = build_parser().parse_args(argv)
    try:
        match options.command:
            case "download":
                download(options.data_dir)
            case "run":
                evaluate(options.models_dir, options.data_dir, options.output_dir, options.workers)
            case "plot":
                summarise(options.output_dir)
            case "photos":
                photos(options.models_dir, options.photos_dir, options.output_dir)
            case "session":
                session(options.file, options.output_dir)
            case "clean":
                clean(options.data_dir)
    except (DownloadError, OSError, ValueError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
