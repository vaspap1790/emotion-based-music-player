import re
import threading
from html import escape
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import gradio as gr
import numpy as np
import pytest
from gradio.data_classes import ImageData

from emotion_music_player import app, design, views
from emotion_music_player.annotation import annotate
from emotion_music_player.app import (
    FAILED,
    NO_FACE,
    NO_PHOTO,
    UNREADABLE,
    analyse,
    build_page,
    tolerate_unreadable,
    wait_for_stop,
)
from emotion_music_player.classifier import EmotionPrediction
from emotion_music_player.detection import BoundingBox
from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.palette import EMOTION_COLOURS, to_bgr
from emotion_music_player.playlists import PLAYLISTS, choose_music
from emotion_music_player.recognition import EmotionRecognizer, FaceEmotion


def face(emotion: Emotion, confidence: float = 0.7, side: int = 20, x: int = 5) -> FaceEmotion:
    rest = (1 - confidence) / 6
    scores = {e: confidence if e is emotion else rest for e in EMOTIONS}
    return FaceEmotion(BoundingBox(x, 5, side, side), EmotionPrediction(scores))


class FakeRecognizer(EmotionRecognizer):
    def __init__(self, faces: tuple[FaceEmotion, ...] = (), error: Exception | None = None) -> None:
        self.faces = faces
        self.error = error

    def recognize(self, image: np.ndarray) -> tuple[FaceEmotion, ...]:
        if self.error:
            raise self.error
        return self.faces


PHOTO = np.full((100, 120, 3), 30, dtype=np.uint8)


def find_button(page: gr.Blocks, elem_id: str) -> gr.Button:
    return next(
        block
        for block in page.blocks.values()
        if isinstance(block, gr.Button) and block.elem_id == elem_id
    )


def test_every_emotion_has_its_own_music() -> None:
    assert set(PLAYLISTS) == set(EMOTIONS)
    assert len({playlist.video for playlist in PLAYLISTS.values()}) == len(EMOTIONS)
    for playlist in PLAYLISTS.values():
        assert re.fullmatch(r"[\w-]{11}", playlist.video)
        player, search = urlsplit(playlist.embed_url), urlsplit(playlist.search_url)
        assert player.scheme == search.scheme == "https"
        assert player.path == f"/embed/{playlist.video}"
        assert parse_qs(search.query)["search_query"] == [playlist.search]


def test_youtube_waits_for_the_play_button() -> None:
    music = analyse(FakeRecognizer((face(Emotion.SAD),)), PHOTO).music
    visible, template = music.split("<template>")
    assert 'data-player="open"' in visible
    assert "youtube" not in visible
    assert escape(PLAYLISTS[Emotion.SAD].embed_url) in template
    assert 'data-player="close"' in template


def test_new_photo_button_follows_the_photo() -> None:
    page = build_page(FakeRecognizer(), on_stop=lambda: None)
    button = find_button(page, "new-photo")
    photo = next(b for b in page.blocks.values() if getattr(b, "label", "") == "Your photo")
    on_photo = next(f.fn for f in page.fns.values() if f.targets[0] == (photo._id, "change"))
    clear = next(f for f in page.fns.values() if f.targets[0] == (button._id, "click"))
    assert on_photo is not None
    assert clear.fn is not None

    assert button.visible is False
    assert on_photo(PHOTO)[-1]["visible"] is True
    assert on_photo(None)[-1]["visible"] is False
    assert clear.outputs == [photo]
    assert clear.fn() is None


def test_largest_face_chooses_the_music() -> None:
    choice = choose_music([face(Emotion.SAD, side=10), face(Emotion.HAPPY, side=30)])
    assert choice is not None
    assert choice.emotion is Emotion.HAPPY


def test_unclear_emotion_plays_neutral_music() -> None:
    choice = choose_music([face(Emotion.ANGRY, confidence=0.3)])
    assert choice is not None
    assert choice.is_uncertain
    assert choice.playlist is PLAYLISTS[Emotion.NEUTRAL]


def test_no_face_no_music() -> None:
    assert choose_music([]) is None


def test_annotation_draws_on_a_copy() -> None:
    original = PHOTO.copy()
    result = annotate(PHOTO, [face(Emotion.HAPPY), face(Emotion.SAD, x=95)])
    assert (original == PHOTO).all()
    assert result.shape == PHOTO.shape
    assert (result != PHOTO).any()


def test_page_result_for_a_face() -> None:
    result = analyse(FakeRecognizer((face(Emotion.HAPPY),)), PHOTO)
    assert "5, 5, 20, 20" in result.faces
    assert "--level: 0.700" in result.levels
    assert "You look happy." in result.music
    assert "Feel-good hits" in result.music
    assert EMOTION_COLOURS[Emotion.HAPPY] in result.music


def test_page_result_names_the_largest_of_several_faces() -> None:
    faces = (face(Emotion.SAD, side=30), face(Emotion.HAPPY, side=10, x=60))
    result = analyse(FakeRecognizer(faces), PHOTO)
    assert "The largest face looks sad." in result.music
    assert result.faces.count("<tr style") == 2


def test_page_admits_when_a_face_is_hard_to_read() -> None:
    result = analyse(FakeRecognizer((face(Emotion.ANGRY, confidence=0.3),)), PHOTO)
    assert "hard to read" in result.music
    assert "angry" not in result.music


def test_levels_always_show_every_emotion_in_the_same_order() -> None:
    for levels in (views.render_levels(), views.render_levels({e: 1 / 7 for e in EMOTIONS})):
        positions = [levels.index(f">{emotion.value}<") for emotion in EMOTIONS]
        assert positions == sorted(positions)


def test_every_emotion_has_a_colour_and_a_description() -> None:
    assert set(EMOTION_COLOURS) == set(views.LOOKS) == set(EMOTIONS)
    assert to_bgr("#FF8001") == (1, 128, 255)


def test_page_result_without_photo_or_face() -> None:
    assert NO_PHOTO in analyse(FakeRecognizer(), None).music
    assert NO_FACE in analyse(FakeRecognizer(), PHOTO).music


@pytest.mark.parametrize("error", [ValueError("secret"), RuntimeError("secret")])
def test_failures_become_a_friendly_message(error: Exception) -> None:
    result = analyse(FakeRecognizer(error=error), PHOTO)
    assert FAILED in result.music
    assert "secret" not in result.music
    assert result.annotated is None


def test_unreadable_upload_is_explained(tmp_path: Path) -> None:
    broken = tmp_path / "broken.png"
    broken.write_text("not an image")
    photo = tolerate_unreadable(gr.Image().preprocess)(
        ImageData(path=str(broken), orig_name="broken.png")
    )
    assert UNREADABLE in analyse(FakeRecognizer(), photo).music


def test_page_never_offers_to_share_photos() -> None:
    page = build_page(FakeRecognizer(), on_stop=lambda: None)
    images = [block for block in page.blocks.values() if isinstance(block, gr.Image)]
    annotated = next(image for image in images if image.label == "Recognised emotions")
    assert annotated.buttons == ["download", "fullscreen"]


@pytest.mark.parametrize(("arguments", "opens"), [([], True), (["--no-browser"], False)])
def test_main_serves_only_this_computer(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], opens: bool
) -> None:
    launched: dict[str, object] = {}
    monkeypatch.setattr(app, "create_recognizer", lambda _: None)
    monkeypatch.setattr(gr.Blocks, "launch", lambda _, **options: launched.update(options))
    monkeypatch.setattr(app, "wait_for_stop", lambda _: None)

    assert app.main(arguments) == 0
    assert launched["inbrowser"] is opens
    assert launched["server_name"] == "127.0.0.1"
    assert launched["share"] is False


def test_main_explains_a_busy_port(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*_: object, **__: object) -> None:
        raise OSError("no free port")

    monkeypatch.setattr(app, "create_recognizer", lambda _: None)
    monkeypatch.setattr(gr.Blocks, "launch", fail)

    assert app.main([]) == 1
    assert "Is the port in use?" in caplog.text


def test_stop_button_ends_the_wait_and_closes_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []
    monkeypatch.setattr(app, "STOP_DELAY", 0)
    monkeypatch.setattr(app, "create_recognizer", lambda _: None)
    monkeypatch.setattr(gr.Blocks, "close", lambda _: closed.append(True))

    def press_stop(page: gr.Blocks, **_: object) -> None:
        stop = find_button(page, "stop-player")
        handler = next(f for f in page.fns.values() if f.targets[0][0] == stop._id)
        assert handler.fn is not None
        threading.Timer(0.05, handler.fn).start()

    monkeypatch.setattr(gr.Blocks, "launch", press_stop)

    assert app.main([]) == 0
    assert closed == [True]


def test_ctrl_c_ends_the_wait() -> None:
    class Interrupted(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            raise KeyboardInterrupt

    wait_for_stop(Interrupted())


def test_design_files_are_complete() -> None:
    assert design.head().count("<style>") == design.head().count("</style>") == 1
    assert design.head().count("<script>") == design.head().count("</script>") == 1
    assert "STOPPED_PAGE" not in design.stop_script()
    assert "Moodify has stopped" in design.stop_script()


def test_logo_reaches_the_page_the_tab_and_the_goodbye() -> None:
    assert Path(design.tab_icon()).read_bytes().startswith(b"\x89PNG")
    assert design.logo_url() in views.HEADER
    assert design.logo_url() in design.stop_script()
    assert "LOGO" not in design.stop_script()
    assert build_page(FakeRecognizer(), on_stop=lambda: None).title == "Moodify"
