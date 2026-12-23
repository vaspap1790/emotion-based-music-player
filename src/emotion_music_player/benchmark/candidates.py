"""The pre-trained classifiers under comparison."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from emotion_music_player.classifier import OnnxEmotionClassifier, create_session
from emotion_music_player.downloads import RemoteFile
from emotion_music_player.emotions import Emotion
from emotion_music_player.preprocessing import (
    Preprocessor,
    grayscale_preprocessor,
    rgb_preprocessor,
)


@dataclass(frozen=True, slots=True)
class Candidate:
    """A pre-trained model plus everything needed to run it correctly."""

    name: str
    file: RemoteFile
    preprocess: Preprocessor
    native_labels: Sequence[Emotion | None]

    def load(self, models_dir: Path, threads: int) -> OnnxEmotionClassifier:
        """Create a ready-to-use classifier from the downloaded weights."""
        session = create_session(models_dir / self.file.filename, threads)
        return OnnxEmotionClassifier(session, self.preprocess, self.native_labels)


FERPLUS = Candidate(
    name="FER+ VGG13",
    file=RemoteFile(
        filename="emotion-ferplus-8.onnx",
        url=(
            "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/"
            "4d016bfebdb4122b1f37511c5a9d40b5c87054a8/emotion-ferplus-8.onnx"
        ),
        sha256="a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c",
    ),
    preprocess=grayscale_preprocessor(64),
    native_labels=(
        Emotion.NEUTRAL,
        Emotion.HAPPY,
        Emotion.SURPRISE,
        Emotion.SAD,
        Emotion.ANGRY,
        Emotion.DISGUST,
        Emotion.FEAR,
        None,  # contempt
    ),
)

EMOTIEFFNET = Candidate(
    name="EmotiEffNet-B0",
    file=RemoteFile(
        filename="enet_b0_8_best_vgaf.onnx",
        url=(
            "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/"
            "8de2d590c5d6174cd6c381848db64da54daff46f/"
            "models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx"
        ),
        sha256="fa07e841fd06c7a67ee651ea4e6e4a3a2bb5695f47b37a7da50492526f59c898",
    ),
    preprocess=rgb_preprocessor(224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    native_labels=(
        Emotion.ANGRY,
        None,  # contempt
        Emotion.DISGUST,
        Emotion.FEAR,
        Emotion.HAPPY,
        Emotion.NEUTRAL,
        Emotion.SAD,
        Emotion.SURPRISE,
    ),
)

VIT = Candidate(
    name="ViT-Base",
    file=RemoteFile(
        filename="vit-face-expression.onnx",
        url=(
            "https://huggingface.co/trpakov/vit-face-expression/resolve/"
            "ef0bc6fc34241b6587e7e009e7711357be28c024/onnx/model.onnx"
        ),
        sha256="e279a0eec58bba13c563598268768560c550c6e247676a2cb06bab644b39158a",
    ),
    preprocess=rgb_preprocessor(224, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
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

CANDIDATES: tuple[Candidate, ...] = (FERPLUS, EMOTIEFFNET, VIT)
