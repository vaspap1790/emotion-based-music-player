"""Download pinned files and verify their integrity before they are used."""

import hashlib
import logging
import shutil
import tempfile
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 60
Opener = Callable[[str], AbstractContextManager[IO[bytes]]]


class DownloadError(RuntimeError):
    """The file could not be fetched, or is not the file we expected."""


@dataclass(frozen=True, slots=True)
class RemoteFile:
    """A file pinned to an exact upstream revision and checksum."""

    filename: str
    url: str
    sha256: str


def open_url(url: str) -> AbstractContextManager[IO[bytes]]:
    """Open an HTTPS URL for reading."""
    if not url.startswith("https://"):
        raise DownloadError(f"Refusing non-HTTPS URL: {url}")
    response: AbstractContextManager[IO[bytes]] = urllib.request.urlopen(  # noqa: S310
        url, timeout=TIMEOUT_SECONDS
    )
    return response


def sha256_of(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_file(remote: RemoteFile, directory: Path, opener: Opener = open_url) -> Path:
    """Return the local path of ``remote``, downloading it only if needed.

    The file appears under its final name only after its checksum matched, so an
    interrupted or tampered download is never picked up by a later run.
    """
    target = directory / remote.filename
    if target.exists():
        if sha256_of(target) == remote.sha256:
            return target
        logger.warning("Checksum mismatch for existing %s, downloading it again", target.name)

    directory.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", remote.filename)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        partial = Path(temporary) / remote.filename
        try:
            with opener(remote.url) as source, partial.open("wb") as destination:
                shutil.copyfileobj(source, destination)
        except OSError as error:
            raise DownloadError(f"Could not download {remote.filename}: {error}") from error
        actual = sha256_of(partial)
        if actual != remote.sha256:
            raise DownloadError(
                f"Checksum mismatch for {remote.filename}: expected {remote.sha256}, got {actual}"
            )
        partial.replace(target)
    return target
