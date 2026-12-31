"""XDG path resolution, executable discovery, and calibrated engine constants."""

from __future__ import annotations

import os
import shutil

XDG_DATA_HOME = os.environ.get("XDG_DATA_HOME") or os.path.join(
    os.path.expanduser("~"), ".local", "share"
)
XDG_CACHE_HOME = os.environ.get("XDG_CACHE_HOME") or os.path.join(
    os.path.expanduser("~"), ".cache"
)
XDG_CONFIG_HOME = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
    os.path.expanduser("~"), ".config"
)

MODEL_DIR = os.environ.get("RIFE_MODEL_DIR") or os.path.join(XDG_DATA_HOME, "rife-openvino")
MODEL_PATH = os.path.join(MODEL_DIR, "rife_v4.25_lite.onnx")
HEAVY_MODEL_PATH = os.path.join(MODEL_DIR, "rife_v4.25_heavy.onnx")
TEXT_DET_MODEL_PATH = os.environ.get("RIFE_TEXT_DET_MODEL") or os.path.join(
    MODEL_DIR, "ppocrv5_mobile_det.onnx"
)
TEXT_DET_DEVICE = os.environ.get("RIFE_TEXT_DET_DEVICE") or "CPU"
HUD_SCRIPT = os.path.join(MODEL_DIR, "rife-hud.lua")
CACHE_DIR = os.environ.get("RIFE_CACHE_DIR") or os.path.join(XDG_CACHE_HOME, "rife-openvino")
CAS_SHADER = os.path.join(XDG_CONFIG_HOME, "mpv", "shaders", "CAS-scaled.glsl")
VAAPI_DEV = os.environ.get("RIFE_VAAPI_DEV") or "/dev/dri/renderD128"

MPV_BIN = os.environ.get("RIFE_MPV_BIN") or shutil.which("mpv") or "/usr/bin/mpv"
FFMPEG_BIN = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
FFPROBE_BIN = shutil.which("ffprobe") or "/usr/bin/ffprobe"
YTDLP_BIN = shutil.which("yt-dlp") or os.path.join(os.path.expanduser("~"), ".local", "bin", "yt-dlp")
NOTIFY_BIN = shutil.which("notify-send")

MIN_TMP_FREE_BYTES = 2_000_000_000  # 2.0 GB minimum free /tmp RAM

# Calibrated on real 1080p 24fps anime:
# - True duplicate frames: mean <= 0.0006, hot(>6) <= 0.0035
# - Subtle slow motion on static background: mean >= 0.0015, hot(>6) >= 0.009
# - Extreme discontinuous jumps (large limb jumps, impact frames, smear frames, near-cuts):
#   mean > 0.072 or hot(>25) > 0.22 -> bypass AI morph and emit crisp original frames.
DUP_MEAN_THRESH = 0.0010
DUP_HOT_THRESH = 0.0070
CUT_MEAN_THRESH = 0.072
CUT_HOT25_THRESH = 0.22

# RIFE 2.3 Hybrid 5-channel GPU err_tiles thresholds (16x16 avg -> 4x4 max sub-tile pooling;
# ch0=blend_err, ch1=warp_err with dark-OLED Weber floor 0.12 + 2-LSB deadzone;
# ch2=kin_err, ch3=disp_px in native pixels @ 720p reference scale, scaled by max(1.0, out_h/720.0);
# ch4=raw_blend_err un-Weber-normalized |w0 - w1| * blend_weight in [0, 1], masked to [:sub_row_start]).
TILE_EXTREME_BLEND_THRESH = 0.48
TILE_EXTREME_WARP_THRESH = 0.72
TILE_EXTREME_WARP_BLEND_GATE = 0.20
TILE_EXTREME_BLEND_KIN_GATE = 5.0
TILE_EXTREME_KIN_THRESH = 9.0
TILE_EXTREME_DISP_THRESH = 40.0
TILE_EXTREME_KIN_BLEND_GATE = 0.14
TILE_EXTREME_RAW_BLEND_THRESH = 0.204
TILE_EXTREME_RAW_BLEND_KIN_GATE = 2.9
TILE_EXTREME_RAW_BLEND_DISP_THRESH = 0.215
TILE_EXTREME_RAW_BLEND_DISP_GATE = 28.0
TILE_EXTREME_RAW_BLEND_HEAVY_SCALE = 1.45

TILE_HEAVY_BLEND_THRESH = 0.28
TILE_HEAVY_WARP_THRESH = 0.56
TILE_HEAVY_WARP_BLEND_GATE = 0.14
TILE_HEAVY_BLEND_KIN_GATE = 2.8
TILE_HEAVY_KIN_THRESH = 4.0
TILE_HEAVY_DISP_THRESH = 30.0
TILE_HEAVY_KIN_BLEND_GATE = 0.05
TILE_HEAVY_RAW_BLEND_THRESH = 0.145
TILE_HEAVY_RAW_BLEND_KIN_GATE = 2.0

# LRU cache capacities
ENCODE_CACHE_MAX = 8
SUB_RAW_CACHE_MAX = 12
SUB_PREP_CACHE_MAX = 8
