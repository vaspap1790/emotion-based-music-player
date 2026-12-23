#!/bin/sh
# One-click start on Linux and macOS: gets uv if it is missing, then runs the player.
# Everything uv needs for this project stays in this folder or in uv's own cache.
set -u

UV_VERSION="0.9.8"
INSTALLER_URL="https://astral.sh/uv/${UV_VERSION}/install.sh"

fail() {
    printf '\nError: %s\n' "$1" >&2
    if [ -t 0 ]; then
        printf 'Press Enter to close.'
        read -r _
    fi
    exit 1
}

download() {
    if command -v curl >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -LsSf "$1" -o "$2"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$2" "$1"
    else
        fail "curl or wget is needed to download uv."
    fi
}

install_uv() {
    echo "Installing uv ${UV_VERSION} into this folder..."
    installer=$(mktemp) || fail "Could not create a temporary file."
    if download "$INSTALLER_URL" "$installer"; then
        UV_UNMANAGED_INSTALL="$PWD/.uv" sh "$installer"
    fi
    rm -f "$installer"
    [ -x "$PWD/.uv/uv" ] || fail "uv could not be installed. Check your internet connection."
}

cd "$(dirname "$0")" || fail "Could not open the project folder."

# ONNX Runtime has no package for Intel Macs.
if [ "$(uname -s)" = "Darwin" ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" != "1" ]; then
    fail "Intel Macs are not supported."
fi

if command -v uv >/dev/null 2>&1; then
    uv="uv"
else
    uv="$PWD/.uv/uv"
    [ -x "$uv" ] || install_uv
fi

echo "Starting Moodify. The first start downloads about 500 MB and can take several minutes."
echo "Your browser will open by itself. Use the stop button on the page to end it."
"$uv" run --frozen --no-default-groups emotion-player "$@" ||
    fail "The player stopped unexpectedly. The messages above explain why."
