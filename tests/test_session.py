from pathlib import Path

import cv2
import numpy as np
import pytest

from emotion_music_player import app
from emotion_music_player.classifier import EmotionPrediction
from emotion_music_player.detection import BoundingBox
from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.evaluation import cli
from emotion_music_player.recognition import EmotionRecognizer, FaceEmotion
from emotion_music_player.session import (
    MAX_MOMENTS,
    Moment,
    Session,
    Stretch,
    load_session,
    save_session,
)
from emotion_music_player.views import describe_session, render_session

FRAME = np.full((60, 60, 3), 30, dtype=np.uint8)


def face(emotion: Emotion, confidence: float = 0.7) -> FaceEmotion:
    rest = (1 - confidence) / 6
    scores = {e: confidence if e is emotion else rest for e in EMOTIONS}
    return FaceEmotion(BoundingBox(5, 5, 20, 20), EmotionPrediction(scores))


def session_of(*emotions: Emotion | None) -> Session:
    session = Session()
    for second, emotion in enumerate(emotions):
        session = session.observe([face(emotion)] if emotion else [], now=100.0 + second)
    return session


class FakeRecognizer(EmotionRecognizer):
    def __init__(self, answer: tuple[FaceEmotion, ...] | Exception) -> None:
        self.answer = answer

    def recognize(self, image: np.ndarray) -> tuple[FaceEmotion, ...]:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


MIXED = session_of(
    Emotion.NEUTRAL, Emotion.NEUTRAL, None, Emotion.HAPPY, Emotion.NEUTRAL, Emotion.NEUTRAL
)


def test_time_starts_with_the_first_reading() -> None:
    assert [moment.second for moment in MIXED.moments] == [0, 1, 2, 3, 4, 5]
    assert MIXED.duration == 6


def test_counts_leave_out_unclear_readings() -> None:
    session = MIXED.observe([face(Emotion.ANGRY, confidence=0.3)], now=106.0)
    assert session.counts[Emotion.NEUTRAL] == 4
    assert session.counts[Emotion.ANGRY] == 0
    assert session.shares[Emotion.HAPPY] == pytest.approx(0.2)
    assert session.unclear == 2
    assert session.changes == 2


def test_stretches_join_equal_readings_and_stop_at_pauses() -> None:
    assert MIXED.stretches() == (
        Stretch(Emotion.NEUTRAL, 0, 2),
        Stretch(Emotion.HAPPY, 3, 4),
        Stretch(Emotion.NEUTRAL, 4, 6),
    )
    paused = session_of(Emotion.SAD).observe([face(Emotion.SAD)], now=160.0)
    assert paused.stretches() == (Stretch(Emotion.SAD, 0, 1), Stretch(Emotion.SAD, 60, 61))


def test_session_has_a_longest_length() -> None:
    full = Session(moments=(Moment(0.0, None),) * MAX_MOMENTS)
    assert full.is_full
    assert full.observe([face(Emotion.SAD)], now=1.0) is full


def test_description_names_the_main_emotions() -> None:
    text = describe_session(MIXED)
    assert "neutral most often (80%), then happy (20%)" in text
    assert "changed 2 times" in text
    assert "left out: 1" in text


def test_description_of_special_sessions() -> None:
    assert "Start the camera" in describe_session(Session())
    assert "No clear emotion" in describe_session(session_of(None, None))
    assert "It never changed." in describe_session(session_of(Emotion.SAD, Emotion.SAD))
    assert "changed once" in describe_session(session_of(Emotion.SAD, Emotion.HAPPY))


def test_page_shows_every_track() -> None:
    page = render_session(MIXED)
    assert all(f"<span>{emotion.value}</span>" in page for emotion in EMOTIONS)
    assert page.count("<i ") == 3
    assert "80% (4)" in page
    assert "0:06" in page


def test_session_survives_saving(tmp_path: Path) -> None:
    path = tmp_path / "sessions" / "one.csv"
    save_session(MIXED, path)
    loaded = load_session(path)
    assert [moment.emotion for moment in loaded.moments] == [m.emotion for m in MIXED.moments]
    assert loaded.stretches() == MIXED.stretches()


def test_other_files_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.csv"
    path.write_text("name,age\na,1\n")
    with pytest.raises(ValueError, match="not a saved session"):
        load_session(path)


def test_webcam_frames_extend_the_session() -> None:
    recognizer = FakeRecognizer((face(Emotion.HAPPY),))
    session = app.follow(recognizer, Session(), FRAME, now=5.0)
    assert session.counts[Emotion.HAPPY] == 1
    assert app.follow(recognizer, session, None, now=6.0) is session


def test_a_failing_frame_keeps_the_session() -> None:
    assert app.follow(FakeRecognizer(RuntimeError("secret")), MIXED, FRAME, now=5.0) is MIXED


def test_saving_tells_where_the_file_is(tmp_path: Path) -> None:
    assert "nothing to save" in app.save(Session(), tmp_path)
    message = app.save(MIXED, tmp_path)
    (saved,) = tmp_path.iterdir()
    assert str(saved) in message


def test_failed_saving_is_explained(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.touch()
    assert "could not be saved" in app.save(MIXED, blocked)


def test_session_command_draws_the_chart(tmp_path: Path) -> None:
    saved, output = tmp_path / "one.csv", tmp_path / "report"
    save_session(MIXED, saved)
    assert cli.main(["session", str(saved), "--output-dir", str(output)]) == 0
    assert cv2.imread(str(output / "session.png")) is not None
    assert load_session(output / "session.csv").counts == MIXED.counts

    save_session(Session(), saved)
    assert cli.main(["session", str(saved), "--output-dir", str(output)]) == 1
