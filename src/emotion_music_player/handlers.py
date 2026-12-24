"""What happens when the user gives a photo, a webcam frame or a session to save."""

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
from PIL import Image as PillowImage

from emotion_music_player.annotation import annotate
from emotion_music_player.playlists import choose_music
from emotion_music_player.preprocessing import Image, validate_image
from emotion_music_player.recognition import EmotionRecognizer
from emotion_music_player.session import Session, save_session
from emotion_music_player.views import render_faces, render_levels, render_music, render_notice

logger = logging.getLogger(__name__)

SESSIONS_DIR = Path("sessions")
NO_PHOTO = "Add a photo or take one with the webcam. It stays on this computer."
NO_FACE = "No face found. Try a brighter photo with the face turned to the camera."
UNREADABLE = "This file cannot be read as a photo. Please try a JPG or PNG."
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
