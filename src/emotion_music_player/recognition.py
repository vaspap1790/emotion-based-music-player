"""The image recognition function: a photo in, the emotion of every face out."""

from dataclasses import dataclass
from pathlib import Path

import cv2

from emotion_music_player.classifier import EmotionClassifier, EmotionPrediction
from emotion_music_player.detection import BoundingBox, FaceDetector, create_face_detector
from emotion_music_player.downloads import ensure_file
from emotion_music_player.emotions import Emotion
from emotion_music_player.models import VIT, YUNET_FILE
from emotion_music_player.preprocessing import Image, validate_image


@dataclass(frozen=True, slots=True)
class FaceEmotion:
    """One face: where it is and what it expresses."""

    box: BoundingBox
    prediction: EmotionPrediction

    @property
    def label(self) -> Emotion:
        """The most likely emotion."""
        return self.prediction.label

    @property
    def confidence(self) -> float:
        """The probability of the most likely emotion."""
        return self.prediction.confidence


def crop_face(image: Image, box: BoundingBox) -> Image:
    """Cut out a square around the face, repeating edge pixels outside the photo.

    A square keeps the proportions of the face when the classifier resizes it.
    """
    side = max(box.width, box.height)
    left = box.x + (box.width - side) // 2
    top = box.y + (box.height - side) // 2
    height, width = image.shape[:2]
    visible = image[max(0, top) : min(height, top + side), max(0, left) : min(width, left + side)]
    face: Image = cv2.copyMakeBorder(
        visible,
        max(0, -top),
        max(0, top + side - height),
        max(0, -left),
        max(0, left + side - width),
        cv2.BORDER_REPLICATE,
    ).astype("uint8", copy=False)
    return face


class EmotionRecognizer:
    """Detects every face in a photo and classifies its emotion."""

    def __init__(self, detector: FaceDetector, classifier: EmotionClassifier) -> None:
        """Keep the injected detector and classifier."""
        self._detector = detector
        self._classifier = classifier

    def recognize(self, image: Image) -> tuple[FaceEmotion, ...]:
        """Return label, confidence and box of each face in a BGR image, largest first."""
        validate_image(image)
        return tuple(
            FaceEmotion(face.box, self._classifier.classify(crop_face(image, face.box)))
            for face in self._detector.detect(image)
        )


def create_recognizer(models_dir: Path, threads: int = 4) -> EmotionRecognizer:
    """Download the models if needed and assemble the recogniser."""
    detector = create_face_detector(ensure_file(YUNET_FILE, models_dir))
    ensure_file(VIT.file, models_dir)
    return EmotionRecognizer(detector, VIT.load(models_dir, threads))
