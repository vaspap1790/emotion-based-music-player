"""One colour per emotion, shared by the photo labels and the page."""

from collections.abc import Mapping

from emotion_music_player.emotions import Emotion

# All light enough for dark text.
EMOTION_COLOURS: Mapping[Emotion, str] = {
    Emotion.ANGRY: "#FF6E6E",
    Emotion.DISGUST: "#82C85A",
    Emotion.FEAR: "#BE96FF",
    Emotion.HAPPY: "#FFD73C",
    Emotion.SAD: "#64B4FF",
    Emotion.SURPRISE: "#FFA550",
    Emotion.NEUTRAL: "#D2D2D2",
}


def to_bgr(colour: str) -> tuple[int, int, int]:
    """Convert "#RRGGBB" to the channel order OpenCV draws with."""
    red, green, blue = bytes.fromhex(colour.removeprefix("#"))
    return blue, green, red
