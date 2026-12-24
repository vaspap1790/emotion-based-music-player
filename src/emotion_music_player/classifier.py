"""Emotion classification of a single face crop."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.preprocessing import Image, Preprocessor

MIN_CONFIDENCE = 0.4
"""Below this the emotion is treated as unknown. A starting value, not a tuned one."""


@dataclass(frozen=True, slots=True)
class EmotionPrediction:
    """Probabilities over the seven emotions for one face."""

    scores: dict[Emotion, float]

    @property
    def label(self) -> Emotion:
        """The most likely emotion."""
        return max(self.scores, key=lambda emotion: self.scores[emotion])

    @property
    def confidence(self) -> float:
        """The probability of the most likely emotion."""
        return self.scores[self.label]

    def clear_label(self, min_confidence: float = MIN_CONFIDENCE) -> Emotion | None:
        """The most likely emotion, or ``None`` when it is too uncertain to act on."""
        return self.label if self.confidence >= min_confidence else None


class EmotionClassifier(Protocol):
    """Anything that can read the emotion of a face."""

    def classify(self, face: Image) -> EmotionPrediction:
        """Classify a BGR face crop."""
        ...


class InferenceSession(Protocol):
    """The part of ``onnxruntime.InferenceSession`` we rely on."""

    def get_inputs(self) -> Sequence[Any]:
        """Describe the network inputs."""
        ...

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> Sequence[Any]:
        """Run the network."""
        ...


def softmax(logits: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    """Convert logits to probabilities without overflowing."""
    shifted = np.exp(logits.astype(np.float64) - np.max(logits))
    return np.asarray(shifted / shifted.sum(), dtype=np.float64)


class OnnxEmotionClassifier:
    """Runs any ONNX emotion network and maps its output to the common label set.

    ``native_labels`` lists the network's outputs in order. Outputs marked ``None``
    (e.g. "contempt") are outside our seven classes: they are dropped before the
    softmax, so the remaining probabilities still sum to one.
    """

    def __init__(
        self,
        session: InferenceSession,
        preprocess: Preprocessor,
        native_labels: Sequence[Emotion | None],
    ) -> None:
        """Validate the label mapping and keep the injected session."""
        kept = [label for label in native_labels if label is not None]
        if len(kept) != len(EMOTIONS) or set(kept) != set(EMOTIONS):
            raise ValueError("native_labels must contain each of the seven emotions exactly once")
        self._session = session
        self._preprocess = preprocess
        self._input_name: str = session.get_inputs()[0].name
        self._output_count = len(native_labels)
        self._indices = [list(native_labels).index(emotion) for emotion in EMOTIONS]

    def classify(self, face: Image) -> EmotionPrediction:
        """Classify a BGR face crop."""
        outputs = self._session.run(None, {self._input_name: self._preprocess(face)})
        logits = np.asarray(outputs[0]).reshape(-1)
        if logits.size != self._output_count:
            raise RuntimeError(
                f"Model returned {logits.size} scores but {self._output_count} were expected"
            )
        probabilities = softmax(logits[self._indices])
        return EmotionPrediction(
            dict(zip(EMOTIONS, (float(value) for value in probabilities), strict=True))
        )


def create_session(model_path: Path, threads: int) -> InferenceSession:
    """Load an ONNX model for CPU inference with a fixed number of threads."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session: InferenceSession = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return session
