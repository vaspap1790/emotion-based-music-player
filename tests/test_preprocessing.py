import numpy as np
import pytest

from emotion_music_player.preprocessing import grayscale_preprocessor, rgb_preprocessor


def test_rgb_converts_channels_and_normalises() -> None:
    blue = np.zeros((10, 20, 3), dtype=np.uint8)
    blue[..., 0] = 255  # BGR
    tensor = rgb_preprocessor(224, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))(blue)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert tensor[0, :, 0, 0] == pytest.approx([-1.0, -1.0, 1.0])


def test_grayscale_keeps_raw_pixel_range() -> None:
    tensor = grayscale_preprocessor(64)(np.full((48, 48, 3), 200, dtype=np.uint8))
    assert tensor.shape == (1, 1, 64, 64)
    assert tensor.max() == pytest.approx(200)


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((48, 48), dtype=np.uint8),
        np.zeros((0, 48, 3), dtype=np.uint8),
        np.zeros((48, 48, 3), dtype=np.float32),
    ],
)
def test_rejects_invalid_images(image: np.ndarray) -> None:
    with pytest.raises(ValueError, match="Expected"):
        grayscale_preprocessor(64)(image)
