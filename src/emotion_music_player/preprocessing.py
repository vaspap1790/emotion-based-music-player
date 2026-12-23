"""Turn a BGR face crop into the input tensor each network was trained on."""

from collections.abc import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Tensor = NDArray[np.float32]
Preprocessor = Callable[[Image], Tensor]


def validate_image(image: Image) -> None:
    """Reject anything that is not a non-empty 8-bit BGR image."""
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError(f"Expected a non-empty HxWx3 BGR image, got shape {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 pixels, got {image.dtype}")


def rgb_preprocessor(
    size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    *,
    grayscale: bool = False,
) -> Preprocessor:
    """Build a preprocessor for networks that expect a normalised RGB image (NCHW).

    ``grayscale`` removes the colour first, for networks trained on grayscale photos.
    """
    mean_array = np.array(mean, dtype=np.float32)
    std_array = np.array(std, dtype=np.float32)

    def preprocess(face: Image) -> Tensor:
        validate_image(face)
        rgb = cv2.cvtColor(cv2.resize(face, (size, size)), cv2.COLOR_BGR2RGB)
        if grayscale:
            rgb = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        normalised = (rgb.astype(np.float32) / 255.0 - mean_array) / std_array
        return np.ascontiguousarray(normalised.transpose(2, 0, 1)[np.newaxis], dtype=np.float32)

    return preprocess


def grayscale_preprocessor(size: int) -> Preprocessor:
    """Build a preprocessor for networks that expect raw 0-255 grayscale pixels (NCHW)."""

    def preprocess(face: Image) -> Tensor:
        validate_image(face)
        gray = cv2.cvtColor(cv2.resize(face, (size, size)), cv2.COLOR_BGR2GRAY)
        return gray.astype(np.float32)[np.newaxis, np.newaxis]

    return preprocess
