"""The labelled faces and clips the player is evaluated on."""

import csv
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing import Self

import cv2

from emotion_music_player.benchmark.dataset import FER2013_TEST
from emotion_music_player.downloads import RemoteFile, ensure_file
from emotion_music_player.emotions import Emotion
from emotion_music_player.preprocessing import Image

DOWNLOAD_THREADS = 8

# FER2013 faces that researchers marked as covered or turned (Wang et al., 2020).
_CONDITIONS_URL = (
    "https://raw.githubusercontent.com/kaiwang960112/Challenge-condition-FER-dataset/"
    "e43d7a06e696f3f87feb3cbced739a286bc08679/FERplus_dir/"
)
COVERED_LIST = RemoteFile(
    "jianfei_occlusion_list.txt",
    f"{_CONDITIONS_URL}jianfei_occlusion_list.txt",
    "b9d5c500fe762b1cda4c9fb537e4560fff9d01acabdcebedd57290a9b2f9d903",
)
TURNED_30_LIST = RemoteFile(
    "pose_30_ferplus_list.txt",
    f"{_CONDITIONS_URL}pose_30_ferplus_list.txt",
    "f744e57c115834069ba0ad61c8f81ab578c91514274fa4c79a2ed83691457371",
)
TURNED_45_LIST = RemoteFile(
    "pose_45_ferplus_list.txt",
    f"{_CONDITIONS_URL}pose_45_ferplus_list.txt",
    "89bc5b7bc7243102d05a5d939183ebabb673b1b0fc35f519976bb7686d7877e5",
)
# Gives the FER2013 rows the names used in the lists above.
FACE_NAMES = RemoteFile(
    "fer2013new.csv",
    "https://raw.githubusercontent.com/microsoft/FERPlus/"
    "ae2128abf776409c93e50cf7c9d87180673314e6/fer2013new.csv",
    "9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c",
)

# CREMA-D: 91 actors showing five emotions at three intensities (Cao et al., 2014).
_CREMA_D = "CheyneyComputerScience/CREMA-D/1658cd342dff90010aa843eaeebd53610a08b1dc"
ACTORS = RemoteFile(
    "VideoDemographics.csv",
    f"https://raw.githubusercontent.com/{_CREMA_D}/VideoDemographics.csv",
    "e33ddc8b60bedf98541735801127cbb67098b5957271adbdd5dea8a44294eec3",
)
HUMAN_VOTES = RemoteFile(
    "summaryTable.csv",
    f"https://raw.githubusercontent.com/{_CREMA_D}/processedResults/summaryTable.csv",
    "fb0e382700d32c0d9adc0c6815292215a36bcf912f2657048862c91e3bd2b317",
)
LABEL_FILES = (COVERED_LIST, TURNED_30_LIST, TURNED_45_LIST, FACE_NAMES, ACTORS, HUMAN_VOTES)

CLIP_EMOTIONS: Mapping[str, Emotion] = {
    "ANG": Emotion.ANGRY,
    "DIS": Emotion.DISGUST,
    "FEA": Emotion.FEAR,
    "HAP": Emotion.HAPPY,
    "SAD": Emotion.SAD,
}


class Intensity(StrEnum):
    """How strongly the actor was asked to show the emotion."""

    LOW = "LO"
    MEDIUM = "MD"
    HIGH = "HI"


@dataclass(frozen=True, slots=True)
class Clip:
    """What the name of a CREMA-D clip, such as ``1001_IEO_SAD_LO``, says about it."""

    name: str
    actor: int
    emotion: Emotion
    intensity: Intensity

    @classmethod
    def from_name(cls, name: str) -> Self:
        """Read the actor, emotion and intensity from the name."""
        try:
            actor, _, emotion, intensity = name.split("_")
            return cls(name, int(actor), CLIP_EMOTIONS[emotion], Intensity(intensity))
        except (KeyError, ValueError) as error:
            raise ValueError(f"Not a CREMA-D clip with an intensity: {name!r}") from error


def clip_files() -> tuple[RemoteFile, ...]:
    """List the clips that have an intensity label, with their checksums."""
    listing = (files("emotion_music_player.evaluation") / "clips.csv").read_text(encoding="utf-8")
    return tuple(
        RemoteFile(
            f"{name}.flv",
            f"https://media.githubusercontent.com/media/{_CREMA_D}/VideoFlash/{name}.flv",
            checksum,
        )
        for name, checksum in csv.reader(listing.splitlines())
    )


def clip_directory(data_dir: Path) -> Path:
    """Return the folder that holds the clips."""
    return data_dir / "crema_d"


def download(data_dir: Path) -> None:
    """Fetch the faces, the clips and their labels."""
    for remote in (FER2013_TEST, *LABEL_FILES):
        ensure_file(remote, data_dir)
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        list(pool.map(lambda clip: ensure_file(clip, clip_directory(data_dir)), clip_files()))


def _listed_names(path: Path) -> frozenset[str]:
    """Read image names from lines such as ``1/fer0032227.jpg`` or ``1_fer0033878.png 8 0``."""
    names = (line.split()[0] for line in path.read_text().splitlines() if line.strip())
    return frozenset(Path(name.replace("_", "/")).stem for name in names)


@dataclass(frozen=True, slots=True)
class FaceConditions:
    """What makes a FER2013 face hard to read."""

    covered: bool
    turned_30: bool
    turned_45: bool


def load_conditions(data_dir: Path) -> tuple[FaceConditions, ...]:
    """Return the conditions of every FER2013 test face, in the order of the test file."""
    with (data_dir / FACE_NAMES.filename).open(newline="", encoding="utf-8") as stream:
        names = [
            Path(row["Image name"]).stem
            for row in csv.DictReader(stream)
            if row["Usage"] == "PrivateTest"
        ]
    covered, turned_30, turned_45 = (
        _listed_names(data_dir / remote.filename)
        for remote in (COVERED_LIST, TURNED_30_LIST, TURNED_45_LIST)
    )
    unknown = (covered | turned_30 | turned_45) - set(names)
    if unknown:
        raise ValueError(f"{len(unknown)} listed faces are not in the FER2013 test set")
    return tuple(
        FaceConditions(name in covered, name in turned_30, name in turned_45) for name in names
    )


def load_ages(data_dir: Path) -> dict[int, int]:
    """Return the age of every CREMA-D actor."""
    with (data_dir / ACTORS.filename).open(newline="", encoding="utf-8") as stream:
        return {int(row["ActorID"]): int(row["Age"]) for row in csv.DictReader(stream)}


def load_human_votes(data_dir: Path) -> dict[str, tuple[str, ...]]:
    """Return the emotion most people saw in each silent clip; several when they tied."""
    with (data_dir / HUMAN_VOTES.filename).open(newline="", encoding="utf-8") as stream:
        return {
            row["FileName"]: tuple(row["FaceVote"].split(":")) for row in csv.DictReader(stream)
        }


def human_score(votes: Sequence[str], emotion: Emotion) -> float:
    """Score the human answer: 1 when right, 0 when wrong, a share when votes tied."""
    initial = emotion.value[0].upper()
    return 1 / len(votes) if initial in votes else 0.0


def read_frames(path: Path, positions: Iterable[float]) -> list[Image]:
    """Return the frames at the given relative positions (0 to 1) of a video."""
    capture = cv2.VideoCapture(str(path))
    try:
        frames: list[Image] = []
        while True:
            succeeded, frame = capture.read()
            if not succeeded:
                break
            frames.append(frame.astype("uint8", copy=False))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"Cannot read any frame of {path.name}")
    return [frames[min(int(position * len(frames)), len(frames) - 1)] for position in positions]
