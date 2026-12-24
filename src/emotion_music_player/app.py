"""The local web page: photo or webcam in, annotated photo and playlist out."""

import argparse
import logging
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import gradio as gr
import numpy as np
from PIL import Image as PillowImage

from emotion_music_player import design
from emotion_music_player.annotation import annotate
from emotion_music_player.downloads import DownloadError
from emotion_music_player.playlists import choose_music
from emotion_music_player.preprocessing import Image, validate_image
from emotion_music_player.recognition import EmotionRecognizer, create_recognizer
from emotion_music_player.session import Session, save_session
from emotion_music_player.views import (
    HEADER,
    render_faces,
    render_levels,
    render_music,
    render_notice,
    render_session,
)

logger = logging.getLogger(__name__)

LOCALHOST = "127.0.0.1"
MAX_UPLOAD = "15mb"
IMAGE_HEIGHT = 380
STOP_DELAY = 0.5
"""Seconds for the page to receive the answer to its stop request."""
NO_PHOTO = "Add a photo or take one with the webcam. It stays on this computer."
NO_FACE = "No face found. Try a brighter photo with the face turned to the camera."
UNREADABLE = "This file cannot be read as a photo. Please try a JPG or PNG."
READING_INTERVAL = 1.0
"""Seconds between two readings of a session."""
SESSIONS_DIR = Path("sessions")
FAILED = "Something went wrong while analysing the photo. Please try another one."


def tolerate_unreadable(decode: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Make an upload decoder return an empty image for files it cannot read.

    Gradio decodes uploads before our code runs, and shows only "Error" when that fails.
    An empty image lets ``analyse`` explain the problem instead.
    """

    def tolerant_decode(payload: Any) -> Any:
        try:
            return decode(payload)
        except (OSError, SyntaxError, PillowImage.DecompressionBombError):
            logger.warning("An upload could not be decoded")
            return np.empty((0, 0, 3), dtype=np.uint8)

    return tolerant_decode


class PageResult(NamedTuple):
    """The values of the page's output components, in display order."""

    annotated: Image | None
    levels: str
    music: str
    faces: str


def explain(message: str, photo: Image | None = None) -> PageResult:
    """Show a message in place of the results."""
    return PageResult(photo, render_levels(), render_notice(message), "")


def to_bgr_photo(photo: Image) -> Image:
    """Convert the RGB image of the page to the BGR order the models expect."""
    validate_image(photo)
    image: Image = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR).astype("uint8", copy=False)
    return image


def analyse(recognizer: EmotionRecognizer, photo: Image | None) -> PageResult:
    """Recognise the emotions in an RGB photo and prepare everything the page shows."""
    if photo is None:
        return explain(NO_PHOTO)
    if photo.size == 0:
        return explain(UNREADABLE)
    try:
        image = to_bgr_photo(photo)
        faces = recognizer.recognize(image)
        annotated: Image = cv2.cvtColor(annotate(image, faces), cv2.COLOR_BGR2RGB).astype(
            "uint8", copy=False
        )
    except (RuntimeError, ValueError, cv2.error):
        logger.exception("Recognition failed")
        return explain(FAILED)

    choice = choose_music(faces)
    if choice is None:
        return explain(NO_FACE, photo)
    return PageResult(
        annotated,
        render_levels(faces[0].prediction.scores),
        render_music(choice, len(faces)),
        render_faces(faces),
    )


def follow(
    recognizer: EmotionRecognizer, session: Session, frame: Image | None, now: float
) -> Session:
    """Add the emotion of a webcam frame to the session. A bad frame changes nothing."""
    if frame is None or frame.size == 0 or session.is_full:
        return session
    try:
        return session.observe(recognizer.recognize(to_bgr_photo(frame)), now)
    except (RuntimeError, ValueError, cv2.error):
        logger.exception("A webcam frame could not be read")
        return session


def save(session: Session, directory: Path = SESSIONS_DIR) -> str:
    """Save the readings and return a message for the user."""
    if not session.moments:
        return "There is nothing to save yet. Start the camera first."
    path = directory / f"session-{datetime.now():%Y%m%d-%H%M%S}.csv"
    try:
        save_session(session, path)
    except OSError:
        logger.exception("The session could not be saved")
        return "The session could not be saved. Is the disk full or the folder read-only?"
    return f"Saved the readings, without any picture, to {path}"


def styled_html(value: str = "") -> gr.HTML:
    """Create an HTML block that only our own stylesheet formats."""
    return gr.HTML(value, apply_default_css=False)


def _build_session(recognizer: EmotionRecognizer) -> None:
    """Lay out the session tab: the live camera, the tracks and the buttons."""

    def on_frame(frame: Image | None, session: Session) -> tuple[Session, str]:
        session = follow(recognizer, session, frame, time.monotonic())
        return session, render_session(session)

    def on_clear() -> tuple[Session, str]:
        return Session(), render_session(Session())

    def on_save(session: Session) -> None:
        gr.Info(save(session))

    session = gr.State(Session())
    with gr.Row(elem_classes="stacking-row"):
        with gr.Column(scale=2):
            camera = gr.Image(
                label="Camera",
                sources=["webcam"],
                streaming=True,
                type="numpy",
                height=IMAGE_HEIGHT,
                buttons=[],
            )
            with gr.Row():
                save_button = gr.Button("Save readings", variant="primary")
                clear_button = gr.Button("Start over")
        with gr.Column(scale=3):
            tracks = styled_html(render_session(Session()))
    camera.stream(
        on_frame,
        inputs=[camera, session],
        outputs=[session, tracks],
        stream_every=READING_INTERVAL,
        time_limit=None,
        concurrency_limit=1,
        show_progress="hidden",
        api_visibility="private",
    )
    clear_button.click(on_clear, outputs=[session, tracks], api_visibility="private")
    save_button.click(on_save, inputs=session, api_visibility="private")


def build_page(recognizer: EmotionRecognizer, on_stop: Callable[[], None]) -> gr.Blocks:
    """Lay out the page and connect it to the recogniser and the stop action."""

    def on_photo(photo: Image | None) -> tuple[Any, ...]:
        return *analyse(recognizer, photo), gr.update(visible=photo is not None)

    def clear_photo() -> None:
        """Empty the photo, which resets the results and brings back the upload area."""

    # Photos are personal: no usage statistics, and temporary copies are removed after an hour.
    page: gr.Blocks
    with gr.Blocks(title=design.BRAND, analytics_enabled=False, delete_cache=(600, 3600)) as page:
        with gr.Row(elem_classes="stacking-row top-row"):
            styled_html(HEADER)
            new_photo = gr.Button(
                "New", elem_id="new-photo", variant="primary", scale=0, visible=False
            )
            stop = gr.Button("Stop", elem_id="stop-player", scale=0)
        with gr.Tabs():
            with gr.Tab("Photo") as photo_tab:
                with gr.Row():
                    photo = gr.Image(
                        label="Your photo",
                        sources=["upload", "webcam"],
                        type="numpy",
                        height=IMAGE_HEIGHT,
                    )
                    # Replaced on the object: subclassing gr.Image makes Gradio write a stub.
                    vars(photo)["preprocess"] = tolerate_unreadable(photo.preprocess)
                    # Named buttons leave out "share", which would send the photo elsewhere.
                    annotated = gr.Image(
                        label="Recognised emotions",
                        interactive=False,
                        height=IMAGE_HEIGHT,
                        buttons=["download", "fullscreen"],
                    )
                with gr.Row(elem_classes="stacking-row"):
                    levels = styled_html(render_levels())
                    music = styled_html(render_notice(NO_PHOTO))
                faces = styled_html()
            with gr.Tab("Session") as session_tab:
                _build_session(recognizer)
        photo.change(
            on_photo,
            inputs=photo,
            outputs=[annotated, levels, music, faces, new_photo],
            api_visibility="private",
        )
        new_photo.click(clear_photo, outputs=photo, api_visibility="private")
        session_tab.select(
            lambda: gr.update(visible=False), outputs=new_photo, api_visibility="private"
        )
        photo_tab.select(
            lambda photo: gr.update(visible=photo is not None),
            inputs=photo,
            outputs=new_photo,
            api_visibility="private",
        )
        stop.click(on_stop, js=design.stop_script(), api_visibility="private")
    return page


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
