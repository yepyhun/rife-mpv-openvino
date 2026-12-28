#!/usr/bin/env bash
set -euo pipefail

# Idempotent XDG installer for rife-mpv-openvino.
# Never modifies or overwrites existing mpv.conf or input.conf files.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

BIN_DIR="${HOME}/.local/bin"
DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/rife-openvino"
MPV_CONFIG_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/mpv"
MPV_SCRIPTS_DIR="${MPV_CONFIG_DIR}/scripts"

echo "Installing rife-mpv-openvino..."

mkdir -p "$BIN_DIR" "$DATA_DIR" "$MPV_SCRIPTS_DIR"

install -m 0755 "${REPO_DIR}/bin/rife-anime-play" "${BIN_DIR}/rife-anime-play"
rm -rf "${DATA_DIR}/rife_mpv"
mkdir -p "${DATA_DIR}/rife_mpv"
for pyfile in "${REPO_DIR}"/rife_mpv/*.py; do
    install -m 0644 "$pyfile" "${DATA_DIR}/rife_mpv/$(basename "$pyfile")"
done
install -m 0644 "${REPO_DIR}/mpv/scripts/rife-hud.lua" "${DATA_DIR}/rife-hud.lua"
install -m 0644 "${REPO_DIR}/mpv/scripts/shader-menu.lua" "${MPV_SCRIPTS_DIR}/shader-menu.lua"

echo "  [OK] ${BIN_DIR}/rife-anime-play"
echo "  [OK] ${DATA_DIR}/rife_mpv/"
echo "  [OK] ${DATA_DIR}/rife-hud.lua"
echo "  [OK] ${MPV_SCRIPTS_DIR}/shader-menu.lua"
echo ""

echo "Checking dependencies:"
MISSING=0

check_cmd() {
    local cmd="$1"
    local req="$2"
    if command -v "$cmd" >/dev/null 2>&1; then
        echo "  [OK] ${cmd} ($(command -v "$cmd"))"
    elif [[ "$req" == "required" ]]; then
        echo "  [MISSING] ${cmd} (required)"
        MISSING=1
    else
        echo "  [OPTIONAL] ${cmd} (not found)"
    fi
}

check_py_mod() {
    local mod="$1"
    local pkg="$2"
    if command -v python3 >/dev/null 2>&1 && python3 -c "import ${mod}" >/dev/null 2>&1; then
        echo "  [OK] python3 module: ${mod}"
    else
        echo "  [MISSING] python3 module: ${mod} (install via pip/system package: ${pkg})"
        MISSING=1
    fi
}

check_cmd python3 required
check_py_mod openvino openvino
check_py_mod numpy numpy
check_py_mod PIL Pillow
check_cmd ffmpeg required
check_cmd ffprobe required
check_cmd mpv required
check_cmd curl optional
check_cmd yt-dlp optional
check_cmd notify-send optional

echo ""
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
    echo "Note: ${BIN_DIR} is not currently in your PATH."
    echo "  Add to your shell profile: export PATH=\"\$HOME/.local/bin:\$PATH\""
    echo ""
fi

if [[ ! -f "${DATA_DIR}/rife_v4.25_lite.onnx" ]]; then
    echo "Next step — download the verified RIFE v4.25 ONNX models:"
    echo "  ${REPO_DIR}/scripts/download-models.sh"
    echo ""
fi

echo "Add these keybindings to ${MPV_CONFIG_DIR}/input.conf (not modified automatically):"
echo ""
echo "  k script-binding shader_menu/open"
echo "  Shift+k script-binding shader_menu/cycle"
echo "  Alt+f script-binding shader_menu/rife_toggle"
echo ""
echo "Reference configs: ${REPO_DIR}/mpv/mpv.conf.example and ${REPO_DIR}/mpv/input.conf.example"

if [[ "$MISSING" -ne 0 ]]; then
    echo ""
    echo "Warning: one or more required dependencies are missing (see above)." >&2
fi
