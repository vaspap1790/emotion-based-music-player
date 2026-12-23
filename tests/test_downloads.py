import hashlib
import io
from pathlib import Path

import pytest

from emotion_music_player.downloads import DownloadError, RemoteFile, ensure_file, open_url

CONTENT = b"weights"
REMOTE = RemoteFile("model.onnx", "https://example.com/m", hashlib.sha256(CONTENT).hexdigest())


def unexpected_download(url: str) -> io.BytesIO:
    raise AssertionError("should not download")


def test_downloads_once_then_reuses_the_file(tmp_path: Path) -> None:
    path = ensure_file(REMOTE, tmp_path / "models", opener=lambda url: io.BytesIO(CONTENT))
    assert path.read_bytes() == CONTENT
    assert ensure_file(REMOTE, tmp_path / "models", opener=unexpected_download) == path


def test_replaces_a_corrupted_file(tmp_path: Path) -> None:
    (tmp_path / REMOTE.filename).write_bytes(b"corrupted")
    path = ensure_file(REMOTE, tmp_path, opener=lambda url: io.BytesIO(CONTENT))
    assert path.read_bytes() == CONTENT


def test_wrong_checksum_leaves_nothing_behind(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="Checksum mismatch"):
        ensure_file(REMOTE, tmp_path, opener=lambda url: io.BytesIO(b"tampered"))
    assert list(tmp_path.iterdir()) == []


def test_network_failure_is_reported(tmp_path: Path) -> None:
    def failing(url: str) -> io.BytesIO:
        raise OSError("offline")

    with pytest.raises(DownloadError, match="offline"):
        ensure_file(REMOTE, tmp_path, opener=failing)


def test_refuses_plain_http() -> None:
    with pytest.raises(DownloadError, match="non-HTTPS"):
        open_url("http://example.com/m")
