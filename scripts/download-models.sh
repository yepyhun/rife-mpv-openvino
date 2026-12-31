#!/usr/bin/env bash
set -euo pipefail

# Download and SHA256-verify official AmusementClub vs-mlrt RIFE v4.25 and PP-OCRv5 ONNX models.
# Installs into ${RIFE_MODEL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/rife-openvino}.

BASE_URL="https://github.com/AmusementClub/vs-mlrt/releases/download/external-models"
LITE_ARCHIVE="rife_v4.25_lite.7z"
HEAVY_ARCHIVE="rife_v4.25_heavy.7z"
LITE_ONNX="rife_v4.25_lite.onnx"
HEAVY_ONNX="rife_v4.25_heavy.onnx"
LITE_SHA256="610b5de57cdcfbcce9914c23e60a1cd357779a6f9582a1bcfcb035f8eb38509b"
HEAVY_SHA256="8c2643c13a9ddca1e6b475322cbaafd0e6903e054e000c9193c18bccddce6626"

TEXT_DET_URL="https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/main/inference.onnx"
TEXT_DET_ONNX="ppocrv5_mobile_det.onnx"
TEXT_DET_SHA256="a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"

DEST_DIR="${RIFE_MODEL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/rife-openvino}"
LITE_ONLY=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [--lite-only] [--dest DIR]

Downloads and verifies official AmusementClub vs-mlrt RIFE v4.25 and PP-OCRv5 ONNX models:
  - ${LITE_ONNX} (required)
  - ${HEAVY_ONNX} (Tier-2 hybrid fallback; skipped with --lite-only)
  - ${TEXT_DET_ONNX} (neural hardsub detector)

Options:
  --lite-only   Download ${LITE_ONNX} and ${TEXT_DET_ONNX} (skip ${HEAVY_ONNX})
  --dest DIR    Target directory (default: ${DEST_DIR})
  -h, --help    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --lite-only)
            LITE_ONLY=1
            shift
            ;;
        --dest)
            [[ $# -ge 2 ]] || { echo "Error: --dest requires a directory argument" >&2; exit 1; }
            DEST_DIR="$2"
            shift 2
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

DOWNLOADER=""
if command -v curl >/dev/null 2>&1; then
    DOWNLOADER="curl"
elif command -v wget >/dev/null 2>&1; then
    DOWNLOADER="wget"
else
    echo "Error: neither curl nor wget is installed." >&2
    exit 1
fi

EXTRACTOR=""
if command -v 7z >/dev/null 2>&1; then
    EXTRACTOR="7z"
elif command -v bsdtar >/dev/null 2>&1; then
    EXTRACTOR="bsdtar"
else
    echo "Error: neither 7z (p7zip/7zip) nor bsdtar (libarchive) is installed." >&2
    exit 1
fi

if ! command -v sha256sum >/dev/null 2>&1; then
    echo "Error: sha256sum is required to verify model integrity." >&2
    exit 1
fi

TMPDIR="$(mktemp -d -t rife-models-XXXXXX)"
trap 'rm -rf "$TMPDIR"' EXIT

mkdir -p "$DEST_DIR"

verify_sha256() {
    local file="$1"
    local expected="$2"
    local actual
    actual="$(sha256sum "$file" | awk '{print $1}')"
    [[ "$actual" == "$expected" ]]
}

download_and_install() {
    local archive_name="$1"
    local out_name="$2"
    local expected_sha="$3"
    local dest_file="${DEST_DIR}/${out_name}"

    if [[ -f "$dest_file" ]] && verify_sha256 "$dest_file" "$expected_sha"; then
        echo "[OK] ${dest_file} already installed and verified."
        return 0
    fi

    local url="${BASE_URL}/${archive_name}"
    local archive_path="${TMPDIR}/${archive_name}"
    local extract_dir="${TMPDIR}/extract_${out_name%.onnx}"
    mkdir -p "$extract_dir"

    echo "[..] Downloading ${url}..."
    if [[ "$DOWNLOADER" == "curl" ]]; then
        curl -fL --progress-bar -o "$archive_path" "$url"
    else
        wget -q --show-progress -O "$archive_path" "$url"
    fi

    echo "[..] Extracting ${archive_name} using ${EXTRACTOR}..."
    if [[ "$EXTRACTOR" == "7z" ]]; then
        7z x -y -o"$extract_dir" "$archive_path" >/dev/null
    else
        bsdtar -xf "$archive_path" -C "$extract_dir"
    fi

    local onnx_src
    onnx_src="$(find "$extract_dir" -type f -name '*ensembleFalse*.onnx' | head -n 1 || true)"
    if [[ -z "$onnx_src" ]]; then
        echo "Error: could not find *ensembleFalse*.onnx inside ${archive_name}" >&2
        exit 1
    fi

    echo "[..] Verifying SHA256 for ${out_name}..."
    if ! verify_sha256 "$onnx_src" "$expected_sha"; then
        local actual_sha
        actual_sha="$(sha256sum "$onnx_src" | awk '{print $1}')"
        echo "Error: SHA256 mismatch for ${out_name}!" >&2
        echo "  Expected: ${expected_sha}" >&2
        echo "  Actual:   ${actual_sha}" >&2
        exit 1
    fi

    install -m 0644 "$onnx_src" "${dest_file}.tmp"
    mv -f "${dest_file}.tmp" "$dest_file"
    echo "[OK] Installed ${dest_file}"
}

download_raw_and_install() {
    local url="$1"
    local out_name="$2"
    local expected_sha="$3"
    local dest_file="${DEST_DIR}/${out_name}"

    if [[ -f "$dest_file" ]] && verify_sha256 "$dest_file" "$expected_sha"; then
        echo "[OK] ${dest_file} already installed and verified."
        return 0
    fi

    local dl_path="${TMPDIR}/${out_name}"
    echo "[..] Downloading ${url}..."
    if [[ "$DOWNLOADER" == "curl" ]]; then
        curl -fL --progress-bar -o "$dl_path" "$url"
    else
        wget -q --show-progress -O "$dl_path" "$url"
    fi

    echo "[..] Verifying SHA256 for ${out_name}..."
    if ! verify_sha256 "$dl_path" "$expected_sha"; then
        local actual_sha
        actual_sha="$(sha256sum "$dl_path" | awk '{print $1}')"
        echo "Error: SHA256 mismatch for ${out_name}!" >&2
        echo "  Expected: ${expected_sha}" >&2
        echo "  Actual:   ${actual_sha}" >&2
        exit 1
    fi

    install -m 0644 "$dl_path" "${dest_file}.tmp"
    mv -f "${dest_file}.tmp" "$dest_file"
    echo "[OK] Installed ${dest_file}"
}

download_and_install "$LITE_ARCHIVE" "$LITE_ONNX" "$LITE_SHA256"

if [[ "$LITE_ONLY" -eq 0 ]]; then
    download_and_install "$HEAVY_ARCHIVE" "$HEAVY_ONNX" "$HEAVY_SHA256"
else
    echo "[--] Skipped ${HEAVY_ONNX} (--lite-only)."
fi

download_raw_and_install "$TEXT_DET_URL" "$TEXT_DET_ONNX" "$TEXT_DET_SHA256"

echo ""
echo "Models ready in: ${DEST_DIR}"
