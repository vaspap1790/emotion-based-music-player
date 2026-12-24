from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import prediction

from emotion_music_player.classifier import EmotionPrediction
from emotion_music_player.detection import BoundingBox
from emotion_music_player.emotions import Emotion
from emotion_music_player.evaluation import cli, datasets
from emotion_music_player.evaluation.datasets import Clip, Intensity, human_score, read_frames
from emotion_music_player.evaluation.photos import evaluate_photos, expected_emotion, save_annotated
from emotion_music_player.evaluation.plots import crop_around_face, plot_photos
from emotion_music_player.evaluation.runner import (
    ClipRecord,
    FaceRecord,
    average,
    load_clip_records,
    load_face_records,
    recognise_clip,
    save_records,
)
from emotion_music_player.evaluation.summary import (
    NO_FACE,
    accuracy,
    compare_faces,
    confusion,
    summarise_clips,
    summarise_faces,
)
from emotion_music_player.recognition import EmotionRecognizer, FaceEmotion


class ScriptedRecognizer(EmotionRecognizer):
    """Answers with the next prediction of a list; ``None`` means no face."""

    def __init__(self, answers: list[EmotionPrediction | None]) -> None:
        self.answers = iter(answers)

    def recognize(self, image: np.ndarray) -> tuple[FaceEmotion, ...]:
        answer = next(self.answers)
        return (FaceEmotion(BoundingBox(5, 5, 20, 20), answer),) if answer else ()


FRAME = np.zeros((40, 40, 3), dtype=np.uint8)


def clip_record(
    name: str, answer: Emotion | None, people: float = 1.0, age: int = 25
) -> ClipRecord:
    clip = Clip.from_name(name)
    return ClipRecord(
        name, clip.actor, age, clip.intensity, clip.emotion, answer, clip.emotion, people
    )


CLIPS = tuple(
    clip_record(f"{actor}_IEO_{code}_{level}", Emotion.SAD if code == "SAD" else None, 0.5, age)
    for actor, age in ((1001, 25), (1002, 40), (1003, 74))
    for code in datasets.CLIP_EMOTIONS
    for level in Intensity
)
FACES = tuple(
    FaceRecord(
        index=i,
        truth=Emotion.HAPPY,
        predicted=Emotion.HAPPY if i % 2 else Emotion.SAD,
        covered=i % 4 == 0,
        turned_30=i % 4 == 1,
        turned_45=i % 8 == 1,
        brightness=float(i),
    )
    for i in range(16)
)


def test_clip_name_holds_the_labels() -> None:
    assert Clip.from_name("1001_IEO_SAD_LO") == Clip(
        "1001_IEO_SAD_LO", 1001, Emotion.SAD, Intensity.LOW
    )


@pytest.mark.parametrize("name", ["1001_IEO_SAD_XX", "1001_IEO_NEU_LO", "holiday", "a_b_SAD_LO"])
def test_unknown_clip_names_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match="Not a CREMA-D clip"):
        Clip.from_name(name)


def test_the_listed_clips_are_balanced() -> None:
    clips = [Clip.from_name(Path(remote.filename).stem) for remote in datasets.clip_files()]
    groups = {(clip.emotion, clip.intensity) for clip in clips}
    assert len(clips) == 1365
    assert len(groups) == 15
    assert all(sum((c.emotion, c.intensity) == group for c in clips) == 91 for group in groups)


def test_conditions_follow_the_order_of_the_faces(tmp_path: Path) -> None:
    (tmp_path / datasets.FACE_NAMES.filename).write_text(
        "Usage,Image name\nTraining,fer1.png\nPrivateTest,fer2.png\n"
        "PrivateTest,\nPrivateTest,fer3.png\n"
    )
    (tmp_path / datasets.COVERED_LIST.filename).write_text("1_fer3.png 8 0\n")
    (tmp_path / datasets.TURNED_30_LIST.filename).write_text("1/fer2.jpg\n4/fer3.jpg\n")
    (tmp_path / datasets.TURNED_45_LIST.filename).write_text("1/fer2.jpg\n")

    first, unnamed, last = datasets.load_conditions(tmp_path)
    assert first == datasets.FaceConditions(covered=False, turned_30=True, turned_45=True)
    assert unnamed == datasets.FaceConditions(covered=False, turned_30=False, turned_45=False)
    assert last == datasets.FaceConditions(covered=True, turned_30=True, turned_45=False)

    (tmp_path / datasets.TURNED_45_LIST.filename).write_text("1/fer1.jpg\n")
    with pytest.raises(ValueError, match="not in the FER2013 test set"):
        datasets.load_conditions(tmp_path)


def test_ages_and_votes_are_read(tmp_path: Path) -> None:
    (tmp_path / datasets.ACTORS.filename).write_text('"ActorID","Age"\n1001,51\n')
    (tmp_path / datasets.HUMAN_VOTES.filename).write_text('"FileName","FaceVote"\n"a","S:N"\n')
    assert datasets.load_ages(tmp_path) == {1001: 51}
    assert datasets.load_human_votes(tmp_path) == {"a": ("S", "N")}


@pytest.mark.parametrize(("votes", "score"), [(("S",), 1), (("S", "N"), 0.5), (("N",), 0)])
def test_human_answers_share_ties(votes: tuple[str, ...], score: float) -> None:
    assert human_score(votes, Emotion.SAD) == score


def test_frames_are_taken_at_the_given_positions(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (32, 32))
    for value in range(0, 200, 20):
        writer.write(np.full((32, 32, 3), value, dtype=np.uint8))
    writer.release()

    frames = read_frames(path, (0.1, 0.5, 1.0))
    assert [frame.mean() for frame in frames] == pytest.approx([20, 100, 180], abs=3)


def test_unreadable_clip_is_explained(tmp_path: Path) -> None:
    broken = tmp_path / "broken.flv"
    broken.write_text("not a video")
    with pytest.raises(ValueError, match=r"broken\.flv"):
        read_frames(broken, (0.5,))


def test_five_frames_outvote_one_bad_frame() -> None:
    happy, sad = prediction(Emotion.HAPPY, 0.9), prediction(Emotion.SAD, 0.6)
    recognizer = ScriptedRecognizer([happy, happy, sad, None, happy])
    assert recognise_clip(recognizer, [FRAME] * 5) == (Emotion.SAD, Emotion.HAPPY)


def test_clip_without_a_face_has_no_answer() -> None:
    assert recognise_clip(ScriptedRecognizer([None] * 5), [FRAME] * 5) == (None, None)
    assert average([]) is None


def test_accuracy_interval_is_wider_when_people_repeat() -> None:
    scores = [1.0] * 20 + [0.0] * 20
    single = accuracy(scores)
    grouped = accuracy(scores, [index // 10 for index in range(40)])
    assert single.value == grouped.value == 0.5
    assert single.low < 0.5 < single.high
    assert grouped.high - grouped.low > single.high - single.low


def test_accuracy_needs_scores() -> None:
    with pytest.raises(ValueError, match="at least one"):
        accuracy([])


def test_face_summary_separates_the_conditions() -> None:
    summary = summarise_faces(FACES)
    assert summary["all"].value == 0.5
    assert summary["partly covered"].value == 0
    assert summary["turned 30° or more"].value == 1
    assert summary["turned 45° or more"].count == 2
    assert summary["uncovered, facing camera"].count == 8
    assert summary["darkest quarter"].count == summary["brightest quarter"].count == 4


def lit_face(index: int, truth: Emotion, brightness: float, *, right: bool) -> FaceRecord:
    predicted = truth if right else Emotion.NEUTRAL
    return FaceRecord(index, truth, predicted, index % 3 == 0, False, False, brightness)


def test_comparison_ignores_a_different_mix_of_emotions() -> None:
    # Surprise is always read, sadness never, whatever the light. Bright faces show more surprise.
    emotions = (
        [Emotion.SURPRISE] * 30
        + [Emotion.SAD] * 10
        + [Emotion.SURPRISE, Emotion.SAD, Emotion.SAD, Emotion.SAD] * 10
    )
    faces = [
        lit_face(i, e, 200 if i < 40 else 50, right=e is Emotion.SURPRISE)
        for i, e in enumerate(emotions)
    ]
    faces += [replace(f, turned_30=True, turned_45=True) for f in faces]
    plain = summarise_faces(faces)
    assert plain["brightest quarter"].value - plain["darkest quarter"].value == 0.5
    assert compare_faces(faces)["brightest quarter - darkest quarter"].value == pytest.approx(0)


def test_comparison_needs_every_emotion_in_every_group() -> None:
    faces = [lit_face(i, e, i, right=True) for i, e in enumerate([Emotion.SAD, Emotion.HAPPY] * 2)]
    with pytest.raises(ValueError, match="has no"):
        compare_faces(faces)


def test_clip_summary_and_confusion() -> None:
    summary = summarise_clips(CLIPS)
    assert summary["method"]["one frame"].value == pytest.approx(0.2)
    assert summary["method"]["five frames"].value == 1
    assert summary["method"]["people"].value == 0.5
    assert {name: value.count for name, value in summary["age"].items()} == {
        "20-29": 15,
        "30-49": 15,
        "50-74": 15,
    }
    assert summary["emotion"]["sad"].value == 1
    assert confusion(CLIPS)["sad"] == {"sad": 1}
    assert confusion(CLIPS)["angry"] == {NO_FACE: 1}


def test_records_survive_saving(tmp_path: Path) -> None:
    save_records(FACES, tmp_path / "faces.csv")
    save_records(CLIPS, tmp_path / "clips.csv")
    assert load_face_records(tmp_path / "faces.csv") == FACES
    assert load_clip_records(tmp_path / "clips.csv") == CLIPS


def test_plot_command_writes_summary_and_charts(tmp_path: Path) -> None:
    save_records(FACES, tmp_path / cli.FACES_FILENAME)
    save_records(CLIPS, tmp_path / cli.CLIPS_FILENAME)
    assert cli.main(["--output-dir", str(tmp_path), "plot"]) == 0
    assert (tmp_path / "results.json").exists()
    for chart in ("conditions.png", "confusion.png"):
        assert cv2.imread(str(tmp_path / chart)) is not None


def test_missing_predictions_are_reported(tmp_path: Path) -> None:
    assert cli.main(["--output-dir", str(tmp_path), "plot"]) == 1


def test_clean_deletes_only_downloaded_files(tmp_path: Path) -> None:
    clips, own = datasets.clip_directory(tmp_path), tmp_path / "my_photos" / "happy.jpg"
    for path in (clips / "a.flv", tmp_path / datasets.ACTORS.filename, own):
        path.parent.mkdir(exist_ok=True)
        path.touch()
    assert cli.main(["--data-dir", str(tmp_path), "clean"]) == 0
    assert not clips.exists()
    assert own.exists()
    assert [path.name for path in tmp_path.iterdir()] == ["my_photos"]


def test_photos_are_compared_with_their_names(tmp_path: Path) -> None:
    for name in ("happy_glasses.jpg", "sad.jpg"):
        cv2.imwrite(str(tmp_path / name), FRAME)
    (tmp_path / "notes.txt").touch()
    recognizer = ScriptedRecognizer([prediction(Emotion.HAPPY, 0.9), None])

    glasses, sad = evaluate_photos(recognizer, tmp_path)
    assert glasses.is_correct
    assert not sad.is_correct

    plot_photos([glasses, sad], tmp_path / "photos.png")
    assert cv2.imread(str(tmp_path / "photos.png")) is not None
    assert crop_around_face(glasses).shape == (38, 38, 3)

    save_annotated([glasses, sad], tmp_path / "out")
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == [
        "happy_glasses.jpg",
        "sad.jpg",
    ]


def test_photo_problems_are_explained(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No photos"):
        evaluate_photos(ScriptedRecognizer([]), tmp_path)
    with pytest.raises(ValueError, match="must start with an emotion"):
        expected_emotion(Path("holiday.jpg"))
    (tmp_path / "happy.jpg").write_text("not a photo")
    with pytest.raises(ValueError, match="Cannot read"):
        evaluate_photos(ScriptedRecognizer([]), tmp_path)
