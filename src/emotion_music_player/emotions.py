"""The seven basic emotions the application works with."""

from enum import StrEnum


class Emotion(StrEnum):
    """Common label set shared by every classifier, whatever its native classes."""

    ANGRY = "angry"
    DISGUST = "disgust"
    FEAR = "fear"
    HAPPY = "happy"
    SAD = "sad"
    SURPRISE = "surprise"
    NEUTRAL = "neutral"


EMOTIONS: tuple[Emotion, ...] = tuple(Emotion)
