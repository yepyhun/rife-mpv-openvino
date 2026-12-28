#!/usr/bin/env bash
set -euo pipefail

# Idempotent XDG uninstaller for rife-mpv-openvino.
# Never modifies user mpv.conf or input.conf files.

BIN_FILE="${HOME}/.local/bin/rife-anime-play"
DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/rife-openvino"
CACHE_DIR="${XDG_CACHE_HOME:-${HOME}/.cache}/rife-openvino"
MPV_SCRIPT="${XDG_CONFIG_HOME:-${HOME}/.config}/mpv/scripts/shader-menu.lua"

PURGE=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [--purge]

Removes installed rife-mpv-openvino scripts.

Options:
  --purge     Also remove downloaded ONNX models and OpenVINO GPU cache
  -h, --help  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --purge)
            PURGE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

remove_if_exists() {
    local target="$1"
    if [[ -e "$target" || -L "$target" ]]; then
        rm -f "$target"
        echo "  [REMOVED] ${target}"
    else
        echo "  [SKIP]    ${target} (not present)"
    fi
}

echo "Uninstalling rife-mpv-openvino..."
remove_if_exists "$BIN_FILE"
if [[ -d "${DATA_DIR}/rife_mpv" ]]; then
    rm -rf "${DATA_DIR}/rife_mpv"
    echo "  [REMOVED] ${DATA_DIR}/rife_mpv/"
else
    echo "  [SKIP]    ${DATA_DIR}/rife_mpv/ (not present)"
fi
remove_if_exists "${DATA_DIR}/rife-hud.lua"
remove_if_exists "$MPV_SCRIPT"

if [[ "$PURGE" -eq 1 ]]; then
    if [[ -d "$DATA_DIR" ]]; then
        rm -rf "$DATA_DIR"
        echo "  [PURGED]  ${DATA_DIR}"
    fi
    if [[ -d "$CACHE_DIR" ]]; then
        rm -rf "$CACHE_DIR"
        echo "  [PURGED]  ${CACHE_DIR}"
    fi
else
    if [[ -d "$DATA_DIR" ]]; then
        rmdir "$DATA_DIR" 2>/dev/null || echo "  [KEPT]    ${DATA_DIR} (run with --purge to remove models)"
    fi
    if [[ -d "$CACHE_DIR" ]]; then
        echo "  [KEPT]    ${CACHE_DIR} (run with --purge to remove OpenVINO cache)"
    fi
fi

echo ""
echo "Done. If you added shader_menu bindings to ~/.config/mpv/input.conf, remove them manually."
