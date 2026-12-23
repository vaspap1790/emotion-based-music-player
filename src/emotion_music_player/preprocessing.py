"""Turn a BGR face crop into the input tensor each network was trained on."""

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Tensor = NDArray[np.float32]
Preprocessor = Callable[[Image], Tensor]


def validate_face(face: Image) -> None:
    """Reject anything that is not a non-empty 8-bit BGR image."""
    if face.ndim != 3 or face.shape[2] != 3 or face.size == 0:
        raise ValueError(f"Expected a non-empty HxWx3 BGR image, got shape {face.shape}")
    if face.dtype != np.uint8:
        raise ValueError(f"Expected uint8 pixels, got {face.dtype}")


def rgb_preprocessor(
    size: int, mean: tuple[float, float, float], std: tuple[float, float, float]
) -> Preprocessor:
    """Build a preprocessor for networks that expect a normalised RGB image (NCHW)."""
    mean_array = np.array(mean, dtype=np.float32)
    std_array = np.array(std, dtype=np.float32)

    def preprocess(face: Image) -> Tensor:
        validate_face(face)
        rgb = cv2.cvtColor(cv2.resize(face, (size, size)), cv2.COLOR_BGR2RGB)
        normalised = (rgb.astype(np.float32) / 255.0 - mean_array) / std_array
        return np.ascontiguousarray(normalised.transpose(2, 0, 1)[np.newaxis], dtype=np.float32)

    return preprocess


def grayscale_preprocessor(size: int) -> Preprocessor:
    """Build a preprocessor for networks that expect raw 0-255 grayscale pixels (NCHW)."""

    def preprocess(face: Image) -> Tensor:
        validate_face(face)
        gray = cv2.cvtColor(cv2.resize(face, (size, size)), cv2.COLOR_BGR2GRAY)
        return gray.astype(np.float32)[np.newaxis, np.newaxis]

    return preprocess
