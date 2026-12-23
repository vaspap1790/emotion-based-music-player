from typing import Any

import numpy as np
import pytest

from emotion_music_player.classifier import EmotionPrediction
from emotion_music_player.detection import BoundingBox, DetectedFace, YuNetFaceDetector
from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.recognition import EmotionRecognizer, crop_face


class FakeYuNet:
    """Returns fixed rows instead of running a real network."""

    def __init__(self, rows: list[list[float]] | None) -> None:
        self.rows = None if rows is None else np.array(rows, dtype=np.float32)
        self.input_size: Any = None

    def setInputSize(self, input_size: Any) -> None:  # noqa: N802
        self.input_size = input_size

    def detect(self, image: Any) -> Any:
        assert (image.shape[1], image.shape[0]) == self.input_size
        return 1, self.rows


def row(x: float, y: float, width: float, height: float, score: float = 0.9) -> list[float]:
    return [x, y, width, height, *[0.0] * 10, score]


def blank(height: int, width: int) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_no_faces() -> None:
    assert YuNetFaceDetector(FakeYuNet(None)).detect(blank(100, 100)) == ()


def test_large_photo_is_shrunk_and_boxes_scaled_back() -> None:
    network = FakeYuNet([row(10, 20, 30, 40)])
    faces = YuNetFaceDetector(network, max_side=100).detect(blank(200, 400))

    assert network.input_size == (100, 50)
    assert faces[0].box == BoundingBox(40, 80, 120, 120)  # the bottom is clipped at 200


def test_small_photo_keeps_its_size() -> None:
    network = FakeYuNet(None)
    YuNetFaceDetector(network, max_side=100).detect(blank(30, 40))
    assert network.input_size == (40, 30)


def test_faces_are_clipped_dropped_outside_and_sorted_by_size() -> None:
    rows = [row(-10, -10, 30, 30), row(500, 500, 20, 20), row(40, 40, 50, 50, score=0.7)]
    faces = YuNetFaceDetector(FakeYuNet(rows)).detect(blank(100, 100))

    assert [face.box for face in faces] == [BoundingBox(40, 40, 50, 50), BoundingBox(0, 0, 20, 20)]
    assert faces[0].confidence == pytest.approx(0.7)


def test_detector_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="max_side"):
        YuNetFaceDetector(FakeYuNet(None), max_side=0)
    with pytest.raises(ValueError, match="Expected"):
        YuNetFaceDetector(FakeYuNet(None)).detect(np.zeros((5, 5), dtype=np.uint8))


@pytest.mark.parametrize(
    "box",
    [
        BoundingBox(30, 20, 20, 40),
        BoundingBox(0, 0, 10, 40),
        BoundingBox(90, 60, 10, 40),
        BoundingBox(0, 0, 100, 100),
    ],
)
def test_crop_is_square_even_at_the_edge(box: BoundingBox) -> None:
    side = max(box.width, box.height)
    assert crop_face(blank(100, 100), box).shape == (side, side, 3)


def test_crop_is_centred_and_repeats_edge_pixels() -> None:
    image = blank(40, 40)
    image[:, 0] = 200
    face = crop_face(image, BoundingBox(0, 0, 10, 20))
    assert (face[:, :6] == 200).all()  # five repeated columns plus the original one
    assert (face[:, 6:] == 0).all()


class FakeDetector:
    def detect(self, image: Any) -> tuple[DetectedFace, ...]:
        return (
            DetectedFace(BoundingBox(0, 0, 20, 20), 0.9),
            DetectedFace(BoundingBox(30, 30, 10, 10), 0.8),
        )


class BrightnessClassifier:
    """Calls bright faces happy and dark ones sad."""

    def classify(self, face: Any) -> EmotionPrediction:
        label = Emotion.HAPPY if face.mean() > 100 else Emotion.SAD
        return EmotionPrediction({e: 0.7 if e is label else 0.05 for e in EMOTIONS})


def test_every_face_gets_its_own_emotion() -> None:
    image = blank(50, 50)
    image[:20, :20] = 255
    faces = EmotionRecognizer(FakeDetector(), BrightnessClassifier()).recognize(image)

    assert [face.label for face in faces] == [Emotion.HAPPY, Emotion.SAD]
    assert faces[0].box == BoundingBox(0, 0, 20, 20)
    assert faces[0].confidence == pytest.approx(0.7)


def test_recognizer_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="Expected"):
        EmotionRecognizer(FakeDetector(), BrightnessClassifier()).recognize(
            np.zeros((0, 5, 3), dtype=np.uint8)
        )
