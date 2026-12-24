"""Command line entry point: start the web page on this computer and wait for its stop button."""

import argparse
import logging
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2

from emotion_music_player import design
from emotion_music_player.downloads import DownloadError
from emotion_music_player.page import build_page
from emotion_music_player.recognition import create_recognizer

logger = logging.getLogger(__name__)

LOCALHOST = "127.0.0.1"
MAX_UPLOAD = "15mb"
STOP_DELAY = 0.5
"""Seconds for the page to receive the answer to its stop request."""


def wait_for_stop(stopping: threading.Event) -> None:
    """Block until the stop button or Ctrl+C is pressed."""
    try:
        # Short waits, because Windows does not deliver Ctrl+C during an endless one.
        while not stopping.wait(timeout=0.5):
            pass
        time.sleep(STOP_DELAY)
    except KeyboardInterrupt:
        logger.info("Interrupted")


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(prog="emotion-player", description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--port", type=int, help="default: the first free port from 7860")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    return parser.parse_args(arguments)


def main(arguments: Sequence[str] | None = None) -> int:
    """Start the page on this computer only."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    options: Any = parse_arguments(arguments)
    try:
        recognizer = create_recognizer(options.models_dir)
    except (DownloadError, OSError, cv2.error) as error:
        logger.error("Could not load the models: %s", error)
        return 1
    stopping = threading.Event()
    page = build_page(recognizer, on_stop=stopping.set)
    try:
        page.launch(
            server_name=LOCALHOST,
            server_port=options.port,
            share=False,
            inbrowser=not options.no_browser,
            max_file_size=MAX_UPLOAD,
            theme=design.theme(),
            head=design.head(),
            favicon_path=design.tab_icon(),
            footer_links=[],
            prevent_thread_lock=True,
        )
    except OSError as error:
        logger.error("Could not start the page. Is the port in use? %s", error)
        return 1
    wait_for_stop(stopping)
    page.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
