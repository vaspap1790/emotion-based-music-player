import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="start.sh is for macOS and Linux")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    folder = tmp_path / "a folder with spaces"
    folder.mkdir()
    for name in ("start.sh", "start.command"):
        shutil.copy(ROOT / name, folder)
    return folder


def write_program(path: Path, script: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o755)


def start(
    project: Path, script: str, *arguments: str, path: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [str(project / script), *arguments],
        env={**os.environ, "PATH": path},
        cwd="/",
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


@pytest.mark.parametrize("script", ["start.sh", "start.command"])
def test_uses_the_installed_uv_from_the_project_folder(
    project: Path, tmp_path: Path, script: str
) -> None:
    write_program(tmp_path / "bin/uv", 'echo "folder=$PWD"; echo "arguments=$*"')

    result = start(project, script, "--port", "7999", path=f"{tmp_path / 'bin'}:{SYSTEM_PATH}")

    assert result.returncode == 0
    assert f"folder={project}" in result.stdout
    assert "emotion-player --port 7999" in result.stdout


def test_installs_uv_when_it_is_missing(project: Path, tmp_path: Path) -> None:
    installer = 'mkdir -p "$UV_UNMANAGED_INSTALL"\n'
    installer += 'printf "#!/bin/sh\\necho local uv" > "$UV_UNMANAGED_INSTALL/uv"\n'
    installer += 'chmod +x "$UV_UNMANAGED_INSTALL/uv"\n'
    (tmp_path / "installer").write_text(installer)
    write_program(
        tmp_path / "bin/curl",
        f'while [ "$1" != "-o" ]; do shift; done; cp "{tmp_path / "installer"}" "$2"',
    )

    result = start(project, "start.sh", path=f"{tmp_path / 'bin'}:{SYSTEM_PATH}")

    assert result.returncode == 0, result.stderr
    assert "local uv" in result.stdout


def test_explains_a_failed_installation(project: Path, tmp_path: Path) -> None:
    write_program(tmp_path / "bin/curl", "exit 6")

    result = start(project, "start.sh", path=f"{tmp_path / 'bin'}:{SYSTEM_PATH}")

    assert result.returncode == 1
    assert "uv could not be installed" in result.stderr


def test_reports_when_the_player_fails(project: Path, tmp_path: Path) -> None:
    write_program(tmp_path / "bin/uv", "exit 3")

    result = start(project, "start.sh", path=f"{tmp_path / 'bin'}:{SYSTEM_PATH}")

    assert result.returncode == 1
    assert "stopped unexpectedly" in result.stderr
