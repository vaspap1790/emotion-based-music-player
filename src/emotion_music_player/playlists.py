"""Choose music from the recognised emotions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlencode

from emotion_music_player.emotions import Emotion
from emotion_music_player.recognition import FaceEmotion

MIN_CONFIDENCE = 0.4
"""Below this the emotion is treated as unknown. A starting value, not a tuned one."""


@dataclass(frozen=True, slots=True)
class Playlist:
    """Music for one mood: a long mix that plays in the page, and a search for more."""

    title: str
    reason: str
    video: str
    search: str

    @property
    def embed_url(self) -> str:
        """The mix in YouTube's embedded player, which sets no cookies before it plays."""
        options = urlencode({"autoplay": 1, "playsinline": 1, "rel": 0})
        return f"https://www.youtube-nocookie.com/embed/{self.video}?{options}"

    @property
    def search_url(self) -> str:
        """Similar music on YouTube. Still works if the mix is ever removed."""
        return f"https://www.youtube.com/results?{urlencode({'search_query': self.search})}"


# Unpleasant emotions get music that eases them rather than music that matches them.
PLAYLISTS: Mapping[Emotion, Playlist] = {
    Emotion.HAPPY: Playlist(
        "Feel-good hits", "keeps the good mood going", "D1Zq3PwAKmc", "feel good playlist"
    ),
    Emotion.SAD: Playlist(
        "Warm and comforting", "offers comfort", "UKbZ4r88z3Q", "comforting piano playlist"
    ),
    Emotion.ANGRY: Playlist(
        "Cool down", "helps to calm down", "1ZYbU82GVz4", "calming music playlist"
    ),
    Emotion.FEAR: Playlist(
        "Safe and slow", "eases tension", "WiPXFoVDuLY", "relaxing ambient music playlist"
    ),
    Emotion.DISGUST: Playlist(
        "Fresh start", "shifts attention", "wFy9kud8FHE", "fresh acoustic playlist"
    ),
    Emotion.SURPRISE: Playlist(
        "Discovery", "matches curiosity", "lvHJoXlTyUQ", "new music discovery playlist"
    ),
    Emotion.NEUTRAL: Playlist(
        "Easy background", "stays unobtrusive", "CLeZyIID9Bo", "chill background playlist"
    ),
}


@dataclass(frozen=True, slots=True)
class MusicChoice:
    """The emotion that drives the music and the playlist it leads to."""

    emotion: Emotion
    playlist: Playlist
    is_uncertain: bool


def choose_music(
    faces: Sequence[FaceEmotion],
    playlists: Mapping[Emotion, Playlist] = PLAYLISTS,
    min_confidence: float = MIN_CONFIDENCE,
) -> MusicChoice | None:
    """Follow the largest face, or play neutral music when its emotion is unclear."""
    if not faces:
        return None
    main_face = max(faces, key=lambda face: face.box.area)
    is_uncertain = main_face.confidence < min_confidence
    emotion = Emotion.NEUTRAL if is_uncertain else main_face.label
    return MusicChoice(emotion, playlists[emotion], is_uncertain)
