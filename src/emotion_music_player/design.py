"""The look of the page: theme colours, fonts, styles and the "stopped" screen."""

import json
from base64 import b64encode
from functools import cache
from importlib.resources import files

import gradio as gr

BRAND = "Moodify"
INK = "#10343A"
MIST = "#E1EAE7"
PAPER = "#F6FAF8"
DEEP = "#0A262B"
PANEL = "#133D44"
PANEL_HOVER = "#1D525B"
LINE = "#BACBC6"
LINE_DARK = "#2C5A61"


def _read(name: str) -> str:
    return (files("emotion_music_player") / "static" / name).read_text(encoding="utf-8")


def tab_icon() -> str:
    """Return the path of the logo as a PNG, which every browser accepts as a tab icon."""
    return str(files("emotion_music_player") / "static" / "logo.png")


@cache
def logo_url() -> str:
    """Return the logo as a data address, which also works once the server has stopped."""
    return f"data:image/svg+xml;base64,{b64encode(_read('logo.svg').encode()).decode()}"


@cache
def head() -> str:
    """Return the stylesheet and the music player script for the head of the page."""
    return f"<style>{_read('player.css')}</style><script>{_read('player.js')}</script>"


@cache
def stop_script() -> str:
    """Wait until the server is really gone, then replace the page with a goodbye."""
    page = _read("stopped.html").replace("LOGO", logo_url())
    return _read("stop.js").replace("STOPPED_PAGE", json.dumps(page))


def theme() -> gr.themes.Base:
    """Return the colours and fonts of Gradio's own controls. The fonts ship with Gradio."""
    return gr.themes.Base(
        font=[gr.themes.LocalFont("IBM Plex Sans", weights=(400, 600)), "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_sm,
    ).set(
        body_background_fill=MIST,
        body_background_fill_dark=DEEP,
        body_text_color=INK,
        body_text_color_dark=MIST,
        background_fill_primary=PAPER,
        background_fill_primary_dark=PANEL,
        background_fill_secondary=MIST,
        background_fill_secondary_dark=DEEP,
        block_background_fill=PAPER,
        block_background_fill_dark=PANEL,
        block_border_color=LINE,
        block_border_color_dark=LINE_DARK,
        block_label_background_fill=INK,
        block_label_background_fill_dark=DEEP,
        block_label_text_color=PAPER,
        block_label_text_color_dark=MIST,
        block_label_border_width="0px",
        block_shadow="none",
        border_color_primary=LINE,
        border_color_primary_dark=LINE_DARK,
        color_accent=INK,
        color_accent_soft=MIST,
        color_accent_soft_dark=DEEP,
        button_secondary_background_fill="transparent",
        button_secondary_background_fill_dark="transparent",
        button_secondary_background_fill_hover=INK,
        button_secondary_background_fill_hover_dark=MIST,
        button_secondary_text_color=INK,
        button_secondary_text_color_dark=MIST,
        button_secondary_text_color_hover=PAPER,
        button_secondary_text_color_hover_dark=INK,
        button_secondary_border_color=INK,
        button_secondary_border_color_dark=MIST,
        button_primary_background_fill=INK,
        button_primary_background_fill_dark=MIST,
        button_primary_background_fill_hover=PANEL_HOVER,
        button_primary_background_fill_hover_dark=PAPER,
        button_primary_text_color=PAPER,
        button_primary_text_color_dark=INK,
        button_primary_text_color_hover=PAPER,
        button_primary_text_color_hover_dark=INK,
        button_primary_border_color=INK,
        button_primary_border_color_dark=MIST,
        button_border_width="1px",
    )
