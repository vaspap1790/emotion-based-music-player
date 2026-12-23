"""The labelled faces every candidate is tested on."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from emotion_music_player.downloads import RemoteFile
from emotion_music_player.emotions import Emotion
from emotion_music_player.preprocessing import Image

# FER2013 "PrivateTest" split: 3,589 grayscale 48x48 faces, held out from training.
FER2013_TEST = RemoteFile(
    filename="fer2013_private_test.parquet",
    url=(
        "https://huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest/resolve/"
        "da8d1643649c86bfc2cffba5b744b51fdf329212/"
        "data/privateTest-00000-of-00001-4b8a0715cf1b7560.parquet"
    ),
    sha256="e0b74317d8d3defc79961a297a651e23ee8b0785669484a258e7a389be1fcea0",
)

# Order of the integer labels in the file, as declared in its dataset card.
FER2013_LABELS: tuple[Emotion, ...] = (
    Emotion.ANGRY,
    Emotion.DISGUST,
    Emotion.FEAR,
    Emotion.HAPPY,
    Emotion.SAD,
    Emotion.SURPRISE,
    Emotion.NEUTRAL,
)


@dataclass(frozen=True, slots=True)
class LabelledFace:
    """A face crop (BGR) and the emotion assigned to it by human annotators."""

    image: Image
    emotion: Emotion


def decode_image(encoded: bytes) -> Image:
    """Decode PNG/JPEG bytes to a BGR image."""
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Dataset contains an image that cannot be decoded")
    return np.asarray(image, dtype=np.uint8)


def load_faces(path: Path) -> Sequence[LabelledFace]:
    """Read all labelled faces from the parquet file."""
    rows = pq.read_table(path, columns=["label", "image"]).to_pylist()
    return [
        LabelledFace(decode_image(row["image"]["bytes"]), FER2013_LABELS[row["label"]])
        for row in rows
    ]
