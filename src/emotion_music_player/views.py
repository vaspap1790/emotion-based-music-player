"""The parts of the page that show results, written as HTML."""

from collections.abc import Mapping, Sequence
from html import escape

from emotion_music_player.design import BRAND, logo_url
from emotion_music_player.emotions import EMOTIONS, Emotion
from emotion_music_player.palette import EMOTION_COLOURS
from emotion_music_player.playlists import MusicChoice, Playlist
from emotion_music_player.recognition import FaceEmotion
from emotion_music_player.session import Session

HEADER = f"""
<header class="masthead">
  <img src="{logo_url()}" alt="" width="72" height="72">
  <div>
    <h1>{BRAND}</h1>
    <p>Your emotion-based music player</p>
  </div>
</header>
"""

LOOKS: Mapping[Emotion, str] = {
    Emotion.ANGRY: "angry",
    Emotion.DISGUST: "disgusted",
    Emotion.FEAR: "afraid",
    Emotion.HAPPY: "happy",
    Emotion.SAD: "sad",
    Emotion.SURPRISE: "surprised",
    Emotion.NEUTRAL: "neutral",
}


def render_levels(scores: Mapping[Emotion, float] | None = None) -> str:
    """Draw one meter per emotion, always in the same order, all empty without scores."""
    main = max(scores, key=lambda emotion: scores[emotion]) if scores else None
    channels = "".join(
        _render_channel(emotion, scores[emotion] if scores else None, is_main=emotion is main)
        for emotion in EMOTIONS
    )
    return f"""
<section class="levels">
  <h2>Emotion levels</h2>
  <ul>{channels}</ul>
</section>
"""


def _render_channel(emotion: Emotion, score: float | None, *, is_main: bool) -> str:
    level = 0.0 if score is None else min(max(score, 0.0), 1.0)
    value = "" if score is None else f"{level:.0%}"
    return f"""
<li class="channel{" is-main" if is_main else ""}"
    style="--level: {level:.3f}; --tone: {EMOTION_COLOURS[emotion]}">
  <span class="channel-name">{emotion.value}</span>
  <span class="channel-meter" aria-hidden="true"></span>
  <span class="channel-value">{value}</span>
</li>"""


def render_music(choice: MusicChoice, face_count: int) -> str:
    """Show the playlist as a record sleeve in the colour of the emotion."""
    playlist = choice.playlist
    if choice.is_uncertain:
        reading = "This face is hard to read, so the music stays neutral."
    else:
        who = "You look" if face_count == 1 else "The largest face looks"
        reading = f"{who} {LOOKS[choice.emotion]}."
    return f"""
<article class="sleeve" style="--tone: {EMOTION_COLOURS[choice.emotion]}">
  <div class="record" aria-hidden="true"></div>
  <div class="cover">
    <p class="reading">{escape(reading)}</p>
    <h2>{escape(playlist.title)}</h2>
    <p>This music {escape(playlist.reason)}.</p>
    <button type="button" class="play" data-player="open">Play the music</button>
  </div>
  <template>{_render_player(playlist)}</template>
</article>
"""


def _render_player(playlist: Playlist) -> str:
    # YouTube refuses to play when the page hides its own address, hence the referrer policy.
    return f"""
<div class="player">
  <iframe src="{escape(playlist.embed_url)}" title="{escape(playlist.title)} on YouTube"
    allow="autoplay; encrypted-media; fullscreen; picture-in-picture"
    referrerpolicy="strict-origin-when-cross-origin"></iframe>
  <div class="player-bar">
    <button type="button" data-player="close">Close the music</button>
    <a href="{escape(playlist.search_url)}" target="_blank" rel="noopener noreferrer">
      More like this on YouTube
    </a>
  </div>
</div>
"""


def render_notice(message: str) -> str:
    """Show guidance on an empty sleeve when there is no music to recommend."""
    return f"""
<div class="sleeve is-empty">
  <div class="record" aria-hidden="true"></div>
  <div class="cover"><p class="reading" role="status">{escape(message)}</p></div>
</div>
"""


def describe_session(session: Session) -> str:
    """Say in words what the session shows."""
    if not session.moments:
        return "Start the camera to follow your expression. Pictures are never saved."
    ranked = sorted(session.shares.items(), key=lambda item: item[1], reverse=True)
    (first, first_share), (second, second_share) = ranked[:2]
    if not first_share:
        return "No clear emotion yet. Try more light, with the face turned to the camera."
    sentence = f"You looked {LOOKS[first]} most often ({first_share:.0%})"
    if second_share:
        sentence += f", then {LOOKS[second]} ({second_share:.0%})"
    times = "once" if session.changes == 1 else f"{session.changes} times"
    changes = f"Your expression changed {times}." if session.changes else "It never changed."
    unclear = f" Unclear readings left out: {session.unclear}." if session.unclear else ""
    return f"{sentence}. {changes}{unclear}"


def _share_text(share: float, count: int) -> str:
    return f"{share:.0%} ({count})" if count else ""


def render_session(session: Session) -> str:
    """Draw one track per emotion over time, with its share of the readings beside it."""
    duration = max(session.duration, 1.0)
    notes = {emotion: "" for emotion in EMOTIONS}
    for stretch in session.stretches():
        left = stretch.start / duration * 100
        width = (stretch.end - stretch.start) / duration * 100
        notes[stretch.emotion] += f'<i style="left: {left:.2f}%; width: {width:.2f}%"></i>'
    shares, counts = session.shares, session.counts
    tracks = "".join(
        f"""
<li style="--tone: {EMOTION_COLOURS[emotion]}">
  <span>{emotion.value}</span>
  <span class="track" aria-hidden="true">{notes[emotion]}</span>
  <span class="count">{_share_text(shares[emotion], counts[emotion])}</span>
</li>"""
        for emotion in EMOTIONS
    )
    minutes, seconds = divmod(round(session.duration), 60)
    return f"""
<section class="session">
  <h2>Your expression over time</h2>
  <p>{escape(describe_session(session))}</p>
  <ul>{tracks}</ul>
  <div class="time" aria-hidden="true"><span>0:00</span><span>{minutes}:{seconds:02d}</span></div>
</section>
"""


def render_faces(faces: Sequence[FaceEmotion]) -> str:
    """List every face with its emotion, confidence and position."""
    if not faces:
        return ""
    rows = "".join(_render_face(number, face) for number, face in enumerate(faces, start=1))
    return f"""
<section class="faces">
  <h2>Faces in the photo</h2>
  <table>
    <thead><tr>
      <th scope="col">Face</th><th scope="col">Emotion</th>
      <th scope="col">Confidence</th><th scope="col">Box: x, y, width, height</th>
    </tr></thead>
    <tbody>{rows}</tbody>
  </table>
</section>
"""


def _render_face(number: int, face: FaceEmotion) -> str:
    box = face.box
    return f"""
<tr style="--tone: {EMOTION_COLOURS[face.label]}">
  <td>{number}</td><td><span class="swatch" aria-hidden="true"></span>{face.label.value}</td>
  <td>{face.confidence:.0%}</td><td>{box.x}, {box.y}, {box.width}, {box.height}</td>
</tr>"""
