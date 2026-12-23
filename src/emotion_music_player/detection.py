"""Find faces in a photo."""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from emotion_music_player.preprocessing import Image, validate_image

MAX_DETECTION_SIDE = 640
"""YuNet finds faces of roughly 10-300 pixels, so large photos are shrunk to this side."""

SCORE_THRESHOLD = 0.6
NMS_THRESHOLD = 0.3
MAX_FACES_BEFORE_NMS = 5000


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """A rectangle in pixels, fully inside its image."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        """Size in square pixels."""
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """Where a face is and how sure the detector is that it is a face."""

    box: BoundingBox
    confidence: float


class FaceDetector(Protocol):
    """Anything that can find faces in a BGR image."""

    def detect(self, image: Image) -> tuple[DetectedFace, ...]:
        """Return the faces, largest first."""
        ...


class YuNetNetwork(Protocol):
    """The part of ``cv2.FaceDetectorYN`` we rely on."""

    def setInputSize(self, input_size: Any) -> None:  # noqa: N802
        """Set the (width, height) of the next image."""
        ...

    def detect(self, image: Any) -> Any:
        """Return a status and one row per face: x, y, width, height, landmarks, score."""
        ...


def clip_box(x: float, y: float, width: float, height: float, image: Image) -> BoundingBox | None:
    """Keep the part of a box that lies inside the image, if any."""
    image_height, image_width = image.shape[:2]
    left, top = max(0, round(x)), max(0, round(y))
    right, bottom = min(image_width, round(x + width)), min(image_height, round(y + height))
    if right <= left or bottom <= top:
        return None
    return BoundingBox(left, top, right - left, bottom - top)


class YuNetFaceDetector:
    """Finds faces with the YuNet network."""

    def __init__(self, network: YuNetNetwork, max_side: int = MAX_DETECTION_SIDE) -> None:
        """Keep the injected network."""
        if max_side <= 0:
            raise ValueError("max_side must be positive")
        self._network = network
        self._max_side = max_side
        # The network remembers the image size between calls, so calls must not overlap.
        self._lock = threading.Lock()

    def detect(self, image: Image) -> tuple[DetectedFace, ...]:
        """Return the faces, largest first."""
        validate_image(image)
        height, width = image.shape[:2]
        scale = min(1.0, self._max_side / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = image if scale == 1.0 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        with self._lock:
            self._network.setInputSize(size)
            _, rows = self._network.detect(resized)
        if rows is None:
            return ()

        faces = []
        for row in np.asarray(rows, dtype=np.float64):
            x, y, box_width, box_height = (float(value) / scale for value in row[:4])
            box = clip_box(x, y, box_width, box_height, image)
            if box is not None:
                faces.append(DetectedFace(box, float(row[-1])))
        return tuple(sorted(faces, key=lambda face: face.box.area, reverse=True))


def create_face_detector(model_path: Path) -> YuNetFaceDetector:
    """Load YuNet for CPU inference."""
    network = cv2.FaceDetectorYN.create(
        str(model_path), "", (320, 320), SCORE_THRESHOLD, NMS_THRESHOLD, MAX_FACES_BEFORE_NMS
    )
    return YuNetFaceDetector(network)
