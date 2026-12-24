"""Stand-ins shared by the tests, so that no model is needed."""

from collections.abc import Iterable

import numpy as np

from emotion_music_player.classifier import EmotionPrediction
from emotion_music_player.detection import BoundingBox
from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.recognition import EmotionRecognizer, FaceEmotion


def prediction(emotion: Emotion, confidence: float = 0.7) -> EmotionPrediction:
    rest = (1 - confidence) / (len(EMOTIONS) - 1)
    return EmotionPrediction({e: confidence if e is emotion else rest for e in EMOTIONS})


def face(emotion: Emotion, confidence: float = 0.7, side: int = 20, x: int = 5) -> FaceEmotion:
    return FaceEmotion(BoundingBox(x, 5, side, side), prediction(emotion, confidence))


class FakeRecognizer(EmotionRecognizer):
    """Always gives the same faces, or fails with the given error."""

    def __init__(self, faces: Iterable[FaceEmotion] = (), error: Exception | None = None) -> None:
        self.faces = tuple(faces)
        self.error = error

    def recognize(self, image: np.ndarray) -> tuple[FaceEmotion, ...]:
        if self.error:
            raise self.error
        return self.faces
