from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fakes import prediction

from emotion_music_player.classifier import OnnxEmotionClassifier, softmax
from emotion_music_player.emotions import EMOTIONS, Emotion

FACE = np.zeros((48, 48, 3), dtype=np.uint8)


class FakeSession:
    """Returns fixed scores instead of running a real network."""

    def __init__(self, logits: list[float]) -> None:
        self.logits = logits
        self.received: dict[str, Any] = {}

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="pixels")]

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[Any]:
        self.received = input_feed
        return [np.array([self.logits], dtype=np.float32)]


def fake_preprocess(face: Any) -> Any:
    return np.ones((1, 1, 2, 2), dtype=np.float32)


def test_reorders_native_outputs_and_ignores_unsupported_classes() -> None:
    native = [Emotion.NEUTRAL, None, *[e for e in EMOTIONS if e is not Emotion.NEUTRAL]]
    logits = [2.0, 99.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0]  # contempt scores highest, happy next
    session = FakeSession(logits)

    prediction = OnnxEmotionClassifier(session, fake_preprocess, native).classify(FACE)

    assert prediction.label is Emotion.HAPPY
    assert prediction.confidence == pytest.approx(max(prediction.scores.values()))
    assert sum(prediction.scores.values()) == pytest.approx(1.0)
    assert list(session.received) == ["pixels"]


@pytest.mark.parametrize("labels", [list(EMOTIONS)[:-1], [*EMOTIONS, Emotion.HAPPY], [None] * 7])
def test_rejects_incomplete_or_duplicated_labels(labels: list[Emotion | None]) -> None:
    with pytest.raises(ValueError, match="exactly once"):
        OnnxEmotionClassifier(FakeSession([]), fake_preprocess, labels)


def test_rejects_unexpected_number_of_scores() -> None:
    classifier = OnnxEmotionClassifier(FakeSession([1.0, 2.0]), fake_preprocess, EMOTIONS)
    with pytest.raises(RuntimeError, match="2 scores"):
        classifier.classify(FACE)


def test_softmax_handles_large_values() -> None:
    assert softmax(np.array([1000.0, 1000.0])) == pytest.approx([0.5, 0.5])


def test_unsure_predictions_have_no_clear_label() -> None:
    assert prediction(Emotion.SAD, 0.4).clear_label() is Emotion.SAD
    assert prediction(Emotion.SAD, 0.39).clear_label() is None
