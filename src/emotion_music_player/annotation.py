"""Draw recognised emotions on a photo."""

from collections.abc import Iterable

import cv2

from emotion_music_player.palette import EMOTION_COLOURS, to_bgr
from emotion_music_player.preprocessing import Image, validate_image
from emotion_music_player.recognition import FaceEmotion

BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def annotate(image: Image, faces: Iterable[FaceEmotion]) -> Image:
    """Return a copy of a BGR image with a box and an "emotion NN%" label per face."""
    validate_image(image)
    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale = max(0.4, max(height, width) / 1000)
    text_thickness = max(1, round(scale * 2))
    box_thickness = max(2, round(scale * 5))
    padding = max(2, round(scale * 6))

    for face in faces:
        box, colour = face.box, to_bgr(EMOTION_COLOURS[face.label])
        cv2.rectangle(
            canvas,
            (box.x, box.y),
            (box.x + box.width - 1, box.y + box.height - 1),
            colour,
            box_thickness,
        )
        text = f"{face.label.value} {face.confidence:.0%}"
        (text_width, text_height), baseline = cv2.getTextSize(text, FONT, scale, text_thickness)
        label_width = text_width + 2 * padding
        label_height = text_height + baseline + 2 * padding
        # Above the box when there is room, otherwise just inside its top edge.
        top = box.y - label_height if box.y >= label_height else box.y
        left = max(0, min(box.x, width - label_width))
        cv2.rectangle(
            canvas, (left, top), (left + label_width, top + label_height), colour, cv2.FILLED
        )
        cv2.putText(
            canvas,
            text,
            (left + padding, top + padding + text_height),
            FONT,
            scale,
            BLACK,
            text_thickness,
            cv2.LINE_AA,
        )
    return canvas
