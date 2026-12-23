"""Command line entry point: ``emotion-bench {download,run,plot,clean}``."""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from emotion_music_player.benchmark.candidates import CANDIDATES
from emotion_music_player.benchmark.dataset import FER2013_TEST
from emotion_music_player.benchmark.plots import plot_f1_per_emotion, plot_tradeoff
from emotion_music_player.benchmark.runner import BenchmarkConfig, BenchmarkReport, run_benchmark
from emotion_music_player.downloads import DownloadError, ensure_file

logger = logging.getLogger(__name__)

RESULTS_FILENAME = "results.json"


def download(config: BenchmarkConfig) -> None:
    """Fetch every candidate model and the test set."""
    for candidate in CANDIDATES:
        ensure_file(candidate.file, config.models_dir)
    ensure_file(FER2013_TEST, config.data_dir)


def run(config: BenchmarkConfig, output_dir: Path) -> None:
    """Run the benchmark and write the results and charts."""
    download(config)
    report = run_benchmark(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / RESULTS_FILENAME
    results_path.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
    plot(output_dir)
    for result in report.results:
        logger.info(
            "%-15s accuracy %.1f%%  macro-F1 %.3f  median %.1f ms  p95 %.1f ms  "
            "memory %.0f MB  file %.0f MB",
            result.name,
            result.quality.accuracy * 100,
            result.quality.macro_f1,
            result.latency.median_ms,
            result.latency.p95_ms,
            result.memory_mb,
            result.file_size_mb,
        )


def plot(output_dir: Path) -> None:
    """Draw the charts from the saved results, without measuring again."""
    data = json.loads((output_dir / RESULTS_FILENAME).read_text(encoding="utf-8"))
    report = BenchmarkReport.from_dict(data)
    plot_tradeoff(report, output_dir / "tradeoff.png")
    plot_f1_per_emotion(report, output_dir / "f1_per_emotion.png")


def clean(config: BenchmarkConfig, keep: Sequence[str]) -> None:
    """Delete the test set and every candidate model not listed in ``keep``."""
    unwanted = [config.data_dir / FER2013_TEST.filename]
    unwanted += [
        config.models_dir / candidate.file.filename
        for candidate in CANDIDATES
        if candidate.name not in keep
    ]
    for path in unwanted:
        if path.exists():
            path.unlink()
            logger.info("Deleted %s", path)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(prog="emotion-bench", description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="fetch the models and the test set")
    run_parser = commands.add_parser("run", help="run the benchmark and draw the charts")
    run_parser.add_argument("--output-dir", type=Path, default=Path("reports/model_selection"))
    run_parser.add_argument("--threads", type=int, default=4)
    plot_parser = commands.add_parser("plot", help="redraw the charts from saved results")
    plot_parser.add_argument("--output-dir", type=Path, default=Path("reports/model_selection"))
    clean_parser = commands.add_parser("clean", help="delete the test set and unwanted models")
    clean_parser.add_argument(
        "--keep",
        action="append",
        default=[],
        choices=[candidate.name for candidate in CANDIDATES],
        help="model to keep (can be repeated)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line tool and return its exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    arguments = build_parser().parse_args(argv)
    config = BenchmarkConfig(
        models_dir=arguments.models_dir,
        data_dir=arguments.data_dir,
        threads=getattr(arguments, "threads", 4),
    )
    try:
        match arguments.command:
            case "download":
                download(config)
            case "run":
                run(config, arguments.output_dir)
            case "plot":
                plot(arguments.output_dir)
            case "clean":
                clean(config, arguments.keep)
    except (DownloadError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
