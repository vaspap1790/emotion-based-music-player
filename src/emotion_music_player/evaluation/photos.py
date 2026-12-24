"""Run the player on example photos named ``<emotion>_<condition>.jpg``."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2

from emotion_music_player.annotation import annotate
from emotion_music_player.emotions import Emotion
from emotion_music_player.preprocessing import Image
from emotion_music_player.recognition import EmotionRecognizer, FaceEmotion

PHOTO_TYPES = frozenset({".jpg", ".jpeg", ".png"})


@dataclass(frozen=True, slots=True)
class PhotoResult:
    """What the player saw in one example photo."""

    name: str
    truth: Emotion
    faces: tuple[FaceEmotion, ...]
    annotated: Image

    @property
    def is_correct(self) -> bool:
        """Whether the largest face, which chooses the music, was read correctly."""
        return bool(self.faces) and self.faces[0].label is self.truth


def expected_emotion(path: Path) -> Emotion:
    """Read the intended emotion from the file name."""
    try:
        return Emotion(path.stem.split("_")[0].lower())
    except ValueError as error:
        raise ValueError(f"{path.name} must start with an emotion, e.g. happy_glasses") from error


def evaluate_photos(recognizer: EmotionRecognizer, directory: Path) -> tuple[PhotoResult, ...]:
    """Recognise and annotate every photo of a folder."""
    results = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in PHOTO_TYPES:
            continue
        truth = expected_emotion(path)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read the photo {path.name}")
        photo: Image = image.astype("uint8", copy=False)
        faces = recognizer.recognize(photo)
        results.append(PhotoResult(path.stem, truth, faces, annotate(photo, faces)))
    if not results:
        raise ValueError(f"No photos found in {directory}")
    return tuple(results)


def save_annotated(results: Sequence[PhotoResult], directory: Path) -> None:
    """Write every annotated photo. The new files carry no camera data."""
    directory.mkdir(parents=True, exist_ok=True)
    for result in results:
        if not cv2.imwrite(str(directory / f"{result.name}.jpg"), result.annotated):
            raise OSError(f"Could not write the annotated photo {result.name}")
