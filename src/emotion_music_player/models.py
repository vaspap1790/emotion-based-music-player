"""The pre-trained models the application uses, pinned to exact files."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from emotion_music_player.classifier import OnnxEmotionClassifier, create_session
from emotion_music_player.downloads import RemoteFile
from emotion_music_player.emotions import Emotion
from emotion_music_player.preprocessing import Preprocessor, rgb_preprocessor


@dataclass(frozen=True, slots=True)
class EmotionModel:
    """A pre-trained model plus everything needed to run it correctly."""

    name: str
    file: RemoteFile
    preprocess: Preprocessor
    native_labels: Sequence[Emotion | None]

    def load(self, models_dir: Path, threads: int) -> OnnxEmotionClassifier:
        """Create a ready-to-use classifier from the downloaded weights."""
        session = create_session(models_dir / self.file.filename, threads)
        return OnnxEmotionClassifier(session, self.preprocess, self.native_labels)


# Trained on FER2013, which has only grayscale faces, so colour is removed first.
VIT = EmotionModel(
    name="ViT-Base",
    file=RemoteFile(
        filename="vit-face-expression.onnx",
        url=(
            "https://huggingface.co/trpakov/vit-face-expression/resolve/"
            "ef0bc6fc34241b6587e7e009e7711357be28c024/onnx/model.onnx"
        ),
        sha256="e279a0eec58bba13c563598268768560c550c6e247676a2cb06bab644b39158a",
    ),
    preprocess=rgb_preprocessor(224, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), grayscale=True),
    native_labels=(
        Emotion.ANGRY,
        Emotion.DISGUST,
        Emotion.FEAR,
        Emotion.HAPPY,
        Emotion.NEUTRAL,
        Emotion.SAD,
        Emotion.SURPRISE,
    ),
)

YUNET_FILE = RemoteFile(
    filename="face_detection_yunet_2026may.onnx",
    url=(
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "48b10fa505aeb51fbd127fc60a5c660040e823b7/"
        "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
    ),
    sha256="ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
)
