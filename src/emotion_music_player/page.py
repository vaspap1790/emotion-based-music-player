"""The layout of the web page and the connections between its parts."""

import time
from collections.abc import Callable
from typing import Any

import gradio as gr

from emotion_music_player import design
from emotion_music_player.handlers import NO_PHOTO, analyse, follow, save, tolerate_unreadable
from emotion_music_player.preprocessing import Image
from emotion_music_player.recognition import EmotionRecognizer
from emotion_music_player.session import Session
from emotion_music_player.views import HEADER, render_levels, render_notice, render_session

IMAGE_HEIGHT = 380
READING_INTERVAL = 1.0
"""Seconds between two readings of a session."""


def styled_html(value: str = "") -> gr.HTML:
    """Create an HTML block that only our own stylesheet formats."""
    return gr.HTML(value, apply_default_css=False)


def _build_photo(recognizer: EmotionRecognizer, new_photo: gr.Button) -> gr.Image:
    """Lay out the photo tab: the photo, its emotions and the music. Return the photo."""

    def on_photo(photo: Image | None) -> tuple[Any, ...]:
        return *analyse(recognizer, photo), gr.update(visible=photo is not None)

    with gr.Row():
        photo = gr.Image(
            label="Your photo",
            sources=["upload", "webcam"],
            type="numpy",
            height=IMAGE_HEIGHT,
        )
        # Replaced on the object: subclassing gr.Image makes Gradio write a stub.
        vars(photo)["preprocess"] = tolerate_unreadable(photo.preprocess)
        # Named buttons leave out "share", which would send the photo elsewhere.
        annotated = gr.Image(
            label="Recognised emotions",
            interactive=False,
            height=IMAGE_HEIGHT,
            buttons=["download", "fullscreen"],
        )
    with gr.Row(elem_classes="stacking-row"):
        levels = styled_html(render_levels())
        music = styled_html(render_notice(NO_PHOTO))
    faces = styled_html()
    photo.change(
        on_photo,
        inputs=photo,
        outputs=[annotated, levels, music, faces, new_photo],
        api_visibility="private",
    )
    return photo


def _build_session(recognizer: EmotionRecognizer) -> None:
    """Lay out the session tab: the live camera, the tracks and the buttons."""

    def on_frame(frame: Image | None, session: Session) -> tuple[Session, str]:
        session = follow(recognizer, session, frame, time.monotonic())
        return session, render_session(session)

    def on_clear() -> tuple[Session, str]:
        return Session(), render_session(Session())

    def on_save(session: Session) -> None:
        gr.Info(save(session))

    session = gr.State(Session())
    with gr.Row(elem_classes="stacking-row"):
        with gr.Column(scale=2):
            camera = gr.Image(
                label="Camera",
                sources=["webcam"],
                streaming=True,
                type="numpy",
                height=IMAGE_HEIGHT,
                buttons=[],
            )
            with gr.Row():
                save_button = gr.Button("Save readings", variant="primary")
                clear_button = gr.Button("Start over")
        with gr.Column(scale=3):
            tracks = styled_html(render_session(Session()))
    camera.stream(
        on_frame,
        inputs=[camera, session],
        outputs=[session, tracks],
        stream_every=READING_INTERVAL,
        time_limit=None,
        concurrency_limit=1,
        show_progress="hidden",
        api_visibility="private",
    )
    clear_button.click(on_clear, outputs=[session, tracks], api_visibility="private")
    save_button.click(on_save, inputs=session, api_visibility="private")


def build_page(recognizer: EmotionRecognizer, on_stop: Callable[[], None]) -> gr.Blocks:
    """Lay out the page and connect it to the recogniser and the stop action."""

    def clear_photo() -> None:
        """Empty the photo, which resets the results and brings back the upload area."""

    # Photos are personal: no usage statistics, and temporary copies are removed after an hour.
    page: gr.Blocks
    with gr.Blocks(title=design.BRAND, analytics_enabled=False, delete_cache=(600, 3600)) as page:
        with gr.Row(elem_classes="stacking-row top-row"):
            styled_html(HEADER)
            new_photo = gr.Button(
                "New", elem_id="new-photo", variant="primary", scale=0, visible=False
            )
            stop = gr.Button("Stop", elem_id="stop-player", scale=0)
        with gr.Tabs():
            with gr.Tab("Photo") as photo_tab:
                photo = _build_photo(recognizer, new_photo)
            with gr.Tab("Session") as session_tab:
                _build_session(recognizer)
        new_photo.click(clear_photo, outputs=photo, api_visibility="private")
        session_tab.select(
            lambda: gr.update(visible=False), outputs=new_photo, api_visibility="private"
        )
        photo_tab.select(
            lambda photo: gr.update(visible=photo is not None),
            inputs=photo,
            outputs=new_photo,
            api_visibility="private",
        )
        stop.click(on_stop, js=design.stop_script(), api_visibility="private")
    return page
