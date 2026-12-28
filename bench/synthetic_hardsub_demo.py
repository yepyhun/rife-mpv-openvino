#!/usr/bin/env python3
"""Reproducible synthetic hardsub un-ghosting benchmark & visual comparison.

Generates a deterministic, 100% original 1920x1080 cel-shaded animation test pair
(f0, f1) with exact analytic midpoint ground truth (f_gt at t=0.5) and a static
2-line outlined subtitle stamped across the lower frame (y=76%..96%).

Runs two real OpenVINO GPU pipelines using `rife_v4.25_lite.onnx`:
  1. Before: Raw RIFE v4.25-lite interpolation directly on (f0, f1).
  2. After:  3-stage hardsub protection (temporal-verified detector ->
             quarter-res vertical-linear clean-flow inpainting ->
             OpenVINO GPU Formula B disocclusion un-ghosting ->
             outline-hugging glyph restoration).

Outputs:
  - Exact background-only PSNR (subtitle-band ROI & full-frame) against analytic f_gt
  - Subtitle glyph fidelity PSNR against exact ground-truth static subtitle
  - Per-stage GPU/CPU timing breakdown
  - Publication-grade comparison PNG with 2.8x zoomed detail insets at
    `assets/hardsub-unghost-comparison.png`
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rife_mpv.config import CACHE_DIR, MODEL_DIR  # noqa: E402
from rife_mpv.models import (  # noqa: E402
    build_native_rife_model,
    build_ov_compile_props,
    pick_flow_dims,
)
from rife_mpv.subtitle import (  # noqa: E402
    _dilate_box,
    composite_verified_sub_inplace,
    compute_subtitle_roi,
    detect_single_frame_sub_core,
    prepare_clean_subtitle_frame,
)

_PIL_BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
_PIL_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")

SUBTITLE_LINES = (
    "Optical flow drags static hardsubs across moving cel backgrounds.",
    "Clean-flow inpainting and GPU mask warping eliminate ghosting.",
)


def default_model_dir() -> Path:
    return Path(MODEL_DIR)


def default_cache_dir() -> Path:
    return Path(CACHE_DIR)


def find_bold_sans_font() -> str:
    candidates = [
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    try:
        out = subprocess.check_output(
            ["fc-match", "-f", "%{file}\n", "sans-serif:bold"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out and os.path.isfile(out):
            return out
    except Exception:
        pass
    raise FileNotFoundError(
        "No bold sans-serif TTF font found. Install DejaVu Sans, Noto Sans, or Liberation Sans."
    )


def find_regular_sans_font(fallback: str) -> str:
    candidates = [
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return fallback


# ---------------------------------------------------------------------------
# 1. Deterministic 100% original synthetic cel-shaded scene generator
# ---------------------------------------------------------------------------

def render_cel_scene(width: int, height: int, shift_x: float) -> np.ndarray:
    """Render a crisp 1920x1080 cel-shaded interior + sweeping pleated fabric.

    shift_x: exact analytic horizontal translation (pixels) applied to the
    foreground cel-shaded pleated curtain + embroidered trim so f0 (0),
    f_gt (shift_x/2), and f1 (shift_x) have exact analytic optical flow.
    Non-periodic fold widths prevent optical-flow aliasing on large shifts.
    """
    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]

    # --- Static Background: Warm Stone Wall + Wood Trim + Shaded Table ---
    wall_t = np.clip(yy / 470.0, 0.0, 1.0)
    stone_tex = (
        2.5 * np.sin(xx * 0.018 + yy * 0.011)
        + 1.8 * np.cos(xx * 0.041 - yy * 0.029)
    )
    wall_r = 166.0 - 22.0 * wall_t + stone_tex
    wall_g = 152.0 - 20.0 * wall_t + stone_tex * 0.9
    wall_b = 136.0 - 16.0 * wall_t + stone_tex * 0.8

    mortar_h = (np.abs((yy % 118.0) - 2.0) < 1.5) & (yy < 466.0)
    row_id = np.floor(yy / 118.0)
    mortar_v = (np.abs(((xx + (row_id % 2) * 140.0) % 280.0) - 2.0) < 1.5) & (yy < 466.0)
    mortar = mortar_h | mortar_v
    wall_r = np.where(mortar, wall_r - 16.0, wall_r)
    wall_g = np.where(mortar, wall_g - 15.0, wall_g)
    wall_b = np.where(mortar, wall_b - 13.0, wall_b)

    tbl_t = np.clip((yy - 520.0) / (height - 520.0), 0.0, 1.0)
    grain = (
        4.5 * np.sin(yy * 0.14 + 3.0 * np.sin(xx * 0.006))
        + 2.4 * np.sin(yy * 0.37 + xx * 0.004)
    )
    vignette_x = ((xx / width) - 0.5) ** 2
    tbl_r = 132.0 - 32.0 * tbl_t - 34.0 * vignette_x + grain
    tbl_g = 92.0 - 24.0 * tbl_t - 24.0 * vignette_x + grain * 0.72
    tbl_b = 62.0 - 16.0 * tbl_t - 16.0 * vignette_x + grain * 0.48

    plank_seam = np.zeros((height, width), dtype=bool)
    for py in (605.0, 715.0, 845.0, 995.0):
        plank_seam |= np.abs(yy - py) < 1.6
    cx_rel = (xx - width * 0.5) / (0.35 + tbl_t * 0.85)
    for px in (-620.0, -210.0, 210.0, 620.0):
        plank_seam |= (np.abs(cx_rel - px) < 2.2) & (yy >= 520.0)
    tbl_r = np.where(plank_seam, tbl_r * 0.68, tbl_r)
    tbl_g = np.where(plank_seam, tbl_g * 0.68, tbl_g)
    tbl_b = np.where(plank_seam, tbl_b * 0.68, tbl_b)

    bg_r = np.where(yy < 470.0, wall_r, tbl_r)
    bg_g = np.where(yy < 470.0, wall_g, tbl_g)
    bg_b = np.where(yy < 470.0, wall_b, tbl_b)

    trim = (yy >= 470.0) & (yy < 520.0)
    trim_hi = (yy >= 474.0) & (yy < 484.0)
    trim_lo = (yy >= 508.0) & (yy < 518.0)
    trim_ink = (np.abs(yy - 470.0) < 2.0) | (np.abs(yy - 519.0) < 2.0)
    bg_r = np.where(trim, 98.0, bg_r)
    bg_g = np.where(trim, 72.0, bg_g)
    bg_b = np.where(trim, 54.0, bg_b)
    bg_r = np.where(trim_hi, 124.0, bg_r)
    bg_g = np.where(trim_hi, 94.0, bg_g)
    bg_b = np.where(trim_hi, 70.0, bg_b)
    bg_r = np.where(trim_lo, 74.0, bg_r)
    bg_g = np.where(trim_lo, 54.0, bg_g)
    bg_b = np.where(trim_lo, 40.0, bg_b)
    bg_r = np.where(trim_ink, 38.0, bg_r)
    bg_g = np.where(trim_ink, 30.0, bg_g)
    bg_b = np.where(trim_ink, 26.0, bg_b)

    img = np.stack([bg_r, bg_g, bg_b], axis=-1)

    # --- Foreground Layer: Sweeping Cel-Shaded Pleated Fabric + Sash Stripes ---
    # Moves horizontally by exact `shift_x` pixels across the static 2-line subtitle.
    u = xx - shift_x

    y_norm = np.clip((yy - 240.0) / (height - 240.0), 0.0, 1.0)
    left_edge = 110.0 + 170.0 * (1.0 - y_norm) ** 1.4
    right_edge = 1835.0 - 140.0 * (1.0 - y_norm) ** 1.3
    top_edge = 250.0 + 28.0 * np.sin((u - 220.0) * 0.0052) + 14.0 * np.cos(u * 0.011)

    shadow_band = (
        (yy >= top_edge + 12.0)
        & (u >= left_edge - 44.0)
        & (u < left_edge)
    )
    img[shadow_band] *= 0.62

    in_fabric = (yy >= top_edge) & (u >= left_edge) & (u <= right_edge)

    # Non-periodic vertical cel pleats (irregular natural fold spacing gives
    # unambiguous optical-flow features for RIFE's multi-scale pyramid)
    fold_centers = (
        (250.0, 48.0, 1.0),
        (445.0, 58.0, 0.9),
        (670.0, 52.0, 1.0),
        (890.0, 64.0, 0.95),
        (1135.0, 52.0, 1.0),
        (1365.0, 60.0, 0.92),
        (1600.0, 48.0, 1.0),
    )

    def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Smooth heightfield of vertical drapery pleats + soft anti-aliased ink creases
    shade_field = np.ones((height, width), dtype=np.float32) * 0.65
    ink_alpha = np.zeros((height, width), dtype=np.float32)
    for cx, hw, depth in fold_centers:
        dx = u - cx
        trough = np.exp(-0.5 * ((dx - hw * 0.25) / (hw * 0.55)) ** 2)
        deep = np.exp(-0.5 * ((dx + hw * 0.05) / (hw * 0.24)) ** 2)
        shade_field -= (0.72 * trough + 0.45 * deep) * depth
        # Smooth anti-aliased cel crease line (~4px wide, realistic 1080p anime ink)
        c_line = (1.0 - smoothstep(1.2, 3.0, np.abs(dx - 2.0))) * smoothstep(
            top_edge + 18.0, top_edge + 36.0, yy
        )
        ink_alpha = np.maximum(ink_alpha, c_line)

    t_mid = smoothstep(-0.22, -0.02, shade_field)
    t_lit = smoothstep(0.22, 0.42, shade_field)

    # High-contrast warm ivory / ochre-cream / deep umber cel palette
    c_shd = np.array([142.0, 130.0, 114.0], dtype=np.float32)
    c_mid = np.array([198.0, 186.0, 164.0], dtype=np.float32)
    c_lit = np.array([235.0, 224.0, 198.0], dtype=np.float32)

    fab = (
        c_shd[None, None, :] * (1.0 - t_mid[:, :, None])
        + c_mid[None, None, :] * (t_mid[:, :, None] * (1.0 - t_lit[:, :, None]))
        + c_lit[None, None, :] * t_lit[:, :, None]
    )

    # Bold contrasting vertical woven accent ribbons (teal & terracotta)
    # embedded into the moving fabric so horizontal motion across the static
    # white-on-black hardsub is unmistakable at a glance!
    accent_stripes = (
        (345.0, 34.0, (66.0, 114.0, 130.0)),
        (780.0, 40.0, (166.0, 82.0, 68.0)),
        (1248.0, 36.0, (66.0, 114.0, 130.0)),
        (1484.0, 32.0, (166.0, 82.0, 68.0)),
    )
    stripe_shade = 0.78 + 0.20 * t_mid + 0.12 * t_lit
    for sx, shw, scol in accent_stripes:
        d = np.abs(u - sx)
        in_s = 1.0 - smoothstep(shw - 1.5, shw + 1.5, d)
        s_line = 1.0 - smoothstep(1.1, 2.8, np.abs(d - shw))
        ink_alpha = np.maximum(ink_alpha, s_line)
        col_arr = np.stack(
            [scol[0] * stripe_shade, scol[1] * stripe_shade, scol[2] * stripe_shade],
            axis=-1,
        )
        fab = fab * (1.0 - in_s[:, :, None]) + col_arr * in_s[:, :, None]

    # Horizontal decorative border above and below the subtitle band
    ripple = 7.0 * np.sin((u - 120.0) * 0.015) + 3.5 * np.cos(u * 0.031)
    d_b1 = np.abs(yy - (778.0 + ripple))
    d_b2 = np.abs(yy - (1040.0 + ripple * 0.7))
    in_b = np.maximum(1.0 - smoothstep(11.5, 14.0, d_b1), 1.0 - smoothstep(8.0, 10.5, d_b2))
    b_line = np.maximum(
        1.0 - smoothstep(1.1, 2.8, np.abs(d_b1 - 13.0)),
        1.0 - smoothstep(1.1, 2.8, np.abs(d_b2 - 9.5)),
    )
    ink_alpha = np.maximum(ink_alpha, b_line)

    band_col = np.stack(
        [70.0 * stripe_shade, 106.0 * stripe_shade, 122.0 * stripe_shade], axis=-1
    )
    fab = fab * (1.0 - in_b[:, :, None]) + band_col * in_b[:, :, None]

    # Gentle vertical lighting gradient
    fab *= (1.03 - 0.07 * y_norm)[:, :, None]

    # Smooth fabric outer silhouette + border ink
    fab_alpha = (
        smoothstep(top_edge - 1.5, top_edge + 1.5, yy)
        * smoothstep(left_edge - 1.5, left_edge + 1.5, u)
        * (1.0 - smoothstep(right_edge - 1.5, right_edge + 1.5, u))
    )
    border_ink = np.maximum.reduce(
        [
            1.0 - smoothstep(1.5, 3.6, np.abs(u - left_edge)),
            1.0 - smoothstep(1.5, 3.6, np.abs(u - right_edge)),
            1.0 - smoothstep(1.5, 3.6, np.abs(yy - top_edge)),
        ]
    ) * (
        smoothstep(top_edge - 4.0, top_edge - 1.0, yy)
        * smoothstep(left_edge - 4.0, left_edge - 1.0, u)
        * (1.0 - smoothstep(right_edge + 1.0, right_edge + 4.0, u))
    )

    ink_col = np.array([58.0, 48.0, 44.0], dtype=np.float32)
    fab_inked = fab * (1.0 - ink_alpha[:, :, None]) + ink_col[None, None, :] * ink_alpha[:, :, None]
    img = img * (1.0 - fab_alpha[:, :, None]) + fab_inked * fab_alpha[:, :, None]
    img = img * (1.0 - border_ink[:, :, None]) + ink_col[None, None, :] * border_ink[:, :, None]

    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def stamp_hardsub(
    frame_rgb: np.ndarray,
    font_path: str,
    lines: Tuple[str, str] = SUBTITLE_LINES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stamp crisp static 2-line white-fill + dark-outline hardsubs at y=76%..96%."""
    h, w, _ = frame_rgb.shape
    base = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(24, round(h * 0.044))  # ~48 px at 1080p
    stroke_w = max(2, round(h * 0.0040))   # ~4 px crisp dark outline at 1080p
    font = ImageFont.truetype(font_path, font_size)

    line_gap = round(h * 0.022)
    metrics = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_w)
        lw = bbox[2] - bbox[0]
        lh = bbox[3] - bbox[1]
        metrics.append((line, lw, lh, bbox[0], bbox[1]))

    total_h = sum(m[2] for m in metrics) + line_gap * (len(metrics) - 1)
    y_cursor = round(h * 0.875) - total_h // 2

    for line, lw, lh, bx0, by0 in metrics:
        tx = (w - lw) // 2 - bx0
        ty = y_cursor - by0
        draw.text(
            (tx + 3, ty + 3),
            line,
            font=font,
            fill=(10, 10, 14, 210),
            stroke_width=stroke_w,
            stroke_fill=(10, 10, 14, 210),
        )
        draw.text(
            (tx, ty),
            line,
            font=font,
            fill=(252, 252, 252, 255),
            stroke_width=stroke_w,
            stroke_fill=(14, 14, 18, 255),
        )
        y_cursor += lh + line_gap

    alpha = np.array(overlay.getchannel("A"), dtype=np.uint8)
    glyph_mask = alpha > 12
    composited = Image.alpha_composite(base, overlay).convert("RGB")
    return np.ascontiguousarray(np.array(composited, dtype=np.uint8)), glyph_mask


# ---------------------------------------------------------------------------
# 2. OpenVINO GPU RIFE v4.25-lite + Formula B Disocclusion Un-Ghosting Wrapper
# ---------------------------------------------------------------------------

def build_rife_formula_b_model(
    onnx_path: str,
    out_h: int,
    out_w: int,
    flow_h: int,
    flow_w: int,
    cache_dir: Path,
    device: str = "GPU",
):
    import openvino as ov

    core = ov.Core()
    cache_dir.mkdir(parents=True, exist_ok=True)
    core.set_property({"CACHE_DIR": str(cache_dir)})

    _, fused = build_native_rife_model(
        onnx_path,
        out_h,
        out_w,
        flow_h,
        flow_w,
        with_err_tiles=False,
        core=core,
        name_prefix="rife_v425_lite_bench",
    )
    config = build_ov_compile_props(device, "LATENCY")
    t0 = time.perf_counter()
    compiled = core.compile_model(fused, device, config)
    compile_s = time.perf_counter() - t0
    return compiled.create_infer_request(), compile_s


def psnr_masked(pred: np.ndarray, gt: np.ndarray, eval_mask: np.ndarray) -> float:
    diff = pred[eval_mask].astype(np.float64) - gt[eval_mask].astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.99
    return 10.0 * math.log10((255.0 * 255.0) / mse)


# ---------------------------------------------------------------------------
# 4. Publication-grade comparison image composer with 2.8x zoomed detail insets
# ---------------------------------------------------------------------------

def pick_worst_ghost_window(
    before_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    glyph_mask: np.ndarray,
    win_w: int,
    win_h: int,
) -> Tuple[int, int]:
    """Locate the highest-error window cleanly centered vertically on Line 1."""
    h, w, _ = before_rgb.shape
    # Find Line 1 vertical center from glyph_mask (upper half of subtitle band)
    sub_rows = np.flatnonzero(glyph_mask[int(h * 0.78) : int(h * 0.90), :].any(axis=1))
    if sub_rows.size > 0:
        line1_mid = int(h * 0.78) + int((sub_rows[0] + sub_rows[-1]) // 2)
    else:
        line1_mid = int(h * 0.855)
    zy0 = max(int(h * 0.72), min(h - win_h - 4, line1_mid - int(win_h * 0.62)))

    err = np.mean(np.abs(before_rgb.astype(np.float32) - gt_rgb.astype(np.float32)), axis=2)
    x_min = int(w * 0.20)
    x_max = int(w * 0.76) - win_w

    best_score = -1.0
    best_x = (x_min + x_max) // 2
    for x in range(x_min, max(x_min + 1, x_max), 12):
        score = float(err[zy0 : zy0 + win_h, x : x + win_w].mean())
        if score > best_score:
            best_score = score
            best_x = x
    return best_x, zy0


def compose_comparison_image(
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    glyph_mask: np.ndarray,
    shift_px: float,
    roi_psnr_before: float,
    roi_psnr_after: float,
    full_psnr_before: float,
    full_psnr_after: float,
    glyph_psnr_before: float,
    glyph_psnr_after: float,
    bold_font_path: str,
    reg_font_path: str,
    out_path: Path,
) -> None:
    """Compose a ~1280px stacked Before/After comparison + 2.5x zoomed detail strip."""
    h, w, _ = before_rgb.shape
    crop_y0 = int(h * 0.67)
    crop_y1 = h
    crop_x0 = 80
    crop_x1 = w - 80

    panel_w = 1248
    crop_w = crop_x1 - crop_x0
    crop_h = crop_y1 - crop_y0
    panel_h = round(crop_h * (panel_w / crop_w))

    b_crop = Image.fromarray(before_rgb[crop_y0:crop_y1, crop_x0:crop_x1]).resize(
        (panel_w, panel_h), _PIL_LANCZOS
    )
    a_crop = Image.fromarray(after_rgb[crop_y0:crop_y1, crop_x0:crop_x1]).resize(
        (panel_w, panel_h), _PIL_LANCZOS
    )

    # 2.5x zoomed side-by-side detail strip cleanly framing a complete subtitle line
    zoom_gap = 12
    zoom_panel_w = (panel_w - zoom_gap) // 2  # 618 px each
    zoom_src_w = 248  # 618 / 248 = 2.49x zoom
    zoom_src_h = 104
    zoom_panel_h = round(zoom_src_h * (zoom_panel_w / zoom_src_w))  # ~259 px

    zx0, zy0 = pick_worst_ghost_window(before_rgb, gt_rgb, glyph_mask, zoom_src_w, zoom_src_h)
    zx1, zy1 = zx0 + zoom_src_w, zy0 + zoom_src_h

    b_zoom = Image.fromarray(before_rgb[zy0:zy1, zx0:zx1]).resize(
        (zoom_panel_w, zoom_panel_h), _PIL_BICUBIC
    )
    a_zoom = Image.fromarray(after_rgb[zy0:zy1, zx0:zx1]).resize(
        (zoom_panel_w, zoom_panel_h), _PIL_BICUBIC
    )

    pad_x = 16
    pad_top = 16
    header_h = 50
    label_h = 34
    gap_mid = 12
    zoom_label_h = 30
    footer_h = 30
    pad_bot = 12

    canvas_w = panel_w + pad_x * 2
    canvas_h = (
        pad_top
        + header_h
        + label_h + panel_h
        + gap_mid
        + label_h + panel_h
        + gap_mid + 4
        + zoom_label_h + zoom_panel_h
        + footer_h + pad_bot
    )

    bg_slate = (17, 20, 26)
    bar_bg = (25, 30, 39)
    border_col = (48, 56, 70)
    text_hi = (238, 242, 248)
    text_dim = (156, 166, 184)
    red_accent = (242, 116, 116)
    green_accent = (108, 224, 152)
    amber_box = (245, 196, 81)

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_slate)
    draw = ImageDraw.Draw(canvas)

    f_title = ImageFont.truetype(bold_font_path, 20)
    f_sub = ImageFont.truetype(reg_font_path, 13)
    f_label = ImageFont.truetype(bold_font_path, 15)
    f_metric = ImageFont.truetype(bold_font_path, 14)
    f_foot = ImageFont.truetype(reg_font_path, 12)

    y = pad_top
    draw.text(
        (pad_x, y),
        f"Hardsub Optical-Flow Protection — Synthetic 1080p Benchmark (t = 0.5, {abs(shift_px):.0f} px/frame sweep)",
        font=f_title,
        fill=text_hi,
    )
    draw.text(
        (pad_x, y + 26),
        "Real Intel Arc 140V OpenVINO GPU (FP16) inference with rife_v4.25_lite.onnx  |  Exact analytic ground-truth midpoint",
        font=f_sub,
        fill=text_dim,
    )
    y += header_h

    delta_roi = roi_psnr_after - roi_psnr_before
    scale_x = panel_w / crop_w
    scale_y = panel_h / crop_h

    def draw_panel(img_pil: Image.Image, title: str, badge: str, badge_col: Tuple[int, int, int], y_pos: int) -> int:
        draw.rectangle(
            [pad_x, y_pos, pad_x + panel_w, y_pos + label_h],
            fill=bar_bg,
            outline=border_col,
            width=1,
        )
        draw.rectangle([pad_x, y_pos, pad_x + 4, y_pos + label_h], fill=badge_col)
        draw.text((pad_x + 14, y_pos + 8), title, font=f_label, fill=text_hi)

        bb = draw.textbbox((0, 0), badge, font=f_metric)
        bw = bb[2] - bb[0]
        draw.text((pad_x + panel_w - bw - 14, y_pos + 9), badge, font=f_metric, fill=badge_col)

        y_img = y_pos + label_h
        canvas.paste(img_pil, (pad_x, y_img))
        draw.rectangle(
            [pad_x, y_img, pad_x + panel_w - 1, y_img + panel_h - 1],
            outline=border_col,
            width=1,
        )
        # Highlight box marking the 2.8x zoom region below
        bx0 = pad_x + round((zx0 - crop_x0) * scale_x)
        by0 = y_img + round((zy0 - crop_y0) * scale_y)
        bx1 = pad_x + round((zx1 - crop_x0) * scale_x)
        by1 = y_img + round((zy1 - crop_y0) * scale_y)
        draw.rectangle([bx0, by0, bx1, by1], outline=amber_box, width=2)
        return y_img + panel_h

    y = draw_panel(
        b_crop,
        "Before — Raw RIFE v4.25-lite (hardsub dragged across moving cel background)",
        f"Subtitle-ROI BG PSNR: {roi_psnr_before:.2f} dB",
        red_accent,
        y,
    )
    y += gap_mid
    y = draw_panel(
        a_crop,
        "After — Clean-Flow Inpainting + GPU Formula B Disocclusion Un-Ghosting",
        f"Subtitle-ROI BG PSNR: {roi_psnr_after:.2f} dB  (+{delta_roi:.2f} dB)",
        green_accent,
        y,
    )
    y += gap_mid + 4

    # 2.8x Zoomed Side-by-Side Detail Insets (nearest-neighbor to show exact pixels)
    zoom_ratio = zoom_panel_w / zoom_src_w
    left_x = pad_x
    right_x = pad_x + zoom_panel_w + zoom_gap

    def draw_zoom(x_pos: int, img_z: Image.Image, title: str, accent: Tuple[int, int, int]) -> None:
        draw.rectangle(
            [x_pos, y, x_pos + zoom_panel_w, y + zoom_label_h],
            fill=bar_bg,
            outline=border_col,
            width=1,
        )
        draw.rectangle([x_pos, y, x_pos + 4, y + zoom_label_h], fill=accent)
        draw.text((x_pos + 12, y + 6), title, font=f_metric, fill=text_hi)
        y_img = y + zoom_label_h
        canvas.paste(img_z, (x_pos, y_img))
        draw.rectangle(
            [x_pos, y_img, x_pos + zoom_panel_w - 1, y_img + zoom_panel_h - 1],
            outline=amber_box,
            width=2,
        )

    draw_zoom(left_x, b_zoom, f"{zoom_ratio:.1f}x Pixel Zoom — Before (dragged ghosts & broken cel ink)", red_accent)
    draw_zoom(right_x, a_zoom, f"{zoom_ratio:.1f}x Pixel Zoom — After (crisp glyphs & intact cel lines)", green_accent)
    y += zoom_label_h + zoom_panel_h

    draw.text(
        (pad_x, y + 10),
        f"BG PSNR (outside glyphs): ROI {roi_psnr_before:.2f} -> {roi_psnr_after:.2f} dB (+{delta_roi:.2f} dB), Full {full_psnr_before:.2f} -> {full_psnr_after:.2f} dB  •  Glyph PSNR: {glyph_psnr_before:.2f} -> {glyph_psnr_after:.2f} dB  •  python3 bench/synthetic_hardsub_demo.py",
        font=f_foot,
        fill=text_dim,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic hardsub un-ghosting benchmark & comparison generator")
    parser.add_argument(
        "--model",
        type=Path,
        default=default_model_dir() / "rife_v4.25_lite.onnx",
        help="Path to rife_v4.25_lite.onnx (default: ${XDG_DATA_HOME:-~/.local/share}/rife-openvino/rife_v4.25_lite.onnx)",
    )
    parser.add_argument(
        "--device",
        default="GPU",
        help="OpenVINO device (default: GPU)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "assets" / "hardsub-unghost-comparison.png",
        help="Output comparison PNG path",
    )
    parser.add_argument(
        "--shift-px",
        type=float,
        default=-36.0,
        help="Analytic foreground sweep in pixels from f0 to f1 (default: -36.0)",
    )
    args = parser.parse_args()

    if not args.model.is_file():
        sys.stderr.write(
            f"Error: model not found at {args.model}\n"
            "Run ./scripts/download-models.sh or pass --model /path/to/rife_v4.25_lite.onnx\n"
        )
        return 1

    out_w, out_h = 1920, 1080
    flow_h, flow_w = pick_flow_dims(out_h, out_w)
    bold_font = find_bold_sans_font()
    reg_font = find_regular_sans_font(bold_font)

    t0 = time.perf_counter()
    bg0 = render_cel_scene(out_w, out_h, shift_x=0.0)
    bg1 = render_cel_scene(out_w, out_h, shift_x=args.shift_px)
    bg_gt = render_cel_scene(out_w, out_h, shift_x=args.shift_px * 0.5)

    f0_rgb, glyph_mask = stamp_hardsub(bg0, bold_font)
    f1_rgb, _ = stamp_hardsub(bg1, bold_font)
    gt_rgb, _ = stamp_hardsub(bg_gt, bold_font)
    gen_ms = (time.perf_counter() - t0) * 1000.0

    f0_u8 = f0_rgb[None, ...]
    f1_u8 = f1_rgb[None, ...]

    req, compile_s = build_rife_formula_b_model(
        str(args.model),
        out_h,
        out_w,
        flow_h,
        flow_w,
        cache_dir=default_cache_dir(),
        device=args.device,
    )

    ts_half = np.array([[[[0.5]]]], dtype=np.float32)
    zero_m = np.zeros((1, 1, out_h // 2, out_w // 2), dtype=np.uint8)

    # Warm up 1 pass
    req.infer([f0_u8, f1_u8, ts_half, zero_m, zero_m])

    # BEFORE: Raw RIFE v4.25-lite
    t_b0 = time.perf_counter()
    req.infer([f0_u8, f1_u8, ts_half, zero_m, zero_m])
    before_u8 = np.array(req.get_output_tensor(0).data, copy=True)
    raw_gpu_ms = (time.perf_counter() - t_b0) * 1000.0

    # AFTER: Full 3-stage Hardsub Protection
    tile_h = (out_h + 63) // 64
    _, sub_y0, sub_y1, sub_x0, sub_x1 = compute_subtitle_roi(out_h, out_w, tile_h)

    t_det0 = time.perf_counter()
    core0, dark0, bands0 = detect_single_frame_sub_core(f0_u8, sub_y0, sub_y1, sub_x0, sub_x1, out_h)
    core1, dark1, bands1 = detect_single_frame_sub_core(f1_u8, sub_y0, sub_y1, sub_x0, sub_x1, out_h)
    if core0 is None or core1 is None:
        raise RuntimeError("Hardsub detector failed on synthetic test pair!")
    inter = int((core0 & core1).sum())
    union = int((core0 | core1).sum())
    iou = inter / max(1, union)
    det_ms = (time.perf_counter() - t_det0) * 1000.0

    t_inp0 = time.perf_counter()
    f0_clean, m0_gpu, comp_m0 = prepare_clean_subtitle_frame(
        f0_u8, core0, dark0, sub_y0, sub_y1, sub_x0, sub_x1, out_h, out_w
    )
    f1_clean, m1_gpu, comp_m1 = prepare_clean_subtitle_frame(
        f1_u8, core1, dark1, sub_y0, sub_y1, sub_x0, sub_x1, out_h, out_w
    )
    inp_ms = (time.perf_counter() - t_inp0) * 1000.0

    t_gpu0 = time.perf_counter()
    req.infer([f0_clean, f1_clean, ts_half, m0_gpu, m1_gpu])
    after_u8 = np.array(req.get_output_tensor(0).data, copy=True)
    guard_gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

    t_comp0 = time.perf_counter()
    composite_verified_sub_inplace(after_u8, f1_u8, comp_m1, sub_y0, sub_y1, sub_x0, sub_x1)
    comp_ms = (time.perf_counter() - t_comp0) * 1000.0

    # Background-only PSNR strictly outside the rendered subtitle glyphs
    glyph_excl = _dilate_box(glyph_mask, 2)
    roi_box = np.zeros((out_h, out_w), dtype=bool)
    roi_box[int(out_h * 0.76) : int(out_h * 0.96), int(out_w * 0.10) : int(out_w * 0.90)] = True

    eval_roi_bg = roi_box & (~glyph_excl)
    eval_full_bg = ~glyph_excl

    roi_psnr_before = psnr_masked(before_u8[0], bg_gt, eval_roi_bg)
    roi_psnr_after = psnr_masked(after_u8[0], bg_gt, eval_roi_bg)
    full_psnr_before = psnr_masked(before_u8[0], bg_gt, eval_full_bg)
    full_psnr_after = psnr_masked(after_u8[0], bg_gt, eval_full_bg)
    glyph_psnr_before = psnr_masked(before_u8[0], gt_rgb, glyph_mask)
    glyph_psnr_after = psnr_masked(after_u8[0], gt_rgb, glyph_mask)

    compose_comparison_image(
        before_u8[0],
        after_u8[0],
        gt_rgb,
        glyph_mask,
        args.shift_px,
        roi_psnr_before,
        roi_psnr_after,
        full_psnr_before,
        full_psnr_after,
        glyph_psnr_before,
        glyph_psnr_after,
        bold_font,
        reg_font,
        args.out,
    )

    print(f"Device:                {args.device} (compile: {compile_s:.2f}s)")
    print(f"Scene synthesis:       {gen_ms:.1f} ms (1920x1080, shift={args.shift_px:+.1f} px)")
    print(f"Hardsub detection:     {det_ms:.2f} ms (bands={len(bands0)}, temporal IoU={iou:.3f})")
    print(f"Clean-flow inpainting: {inp_ms:.2f} ms (2 frames)")
    print(f"GPU infer (raw):       {raw_gpu_ms:.2f} ms")
    print(f"GPU infer (Formula B): {guard_gpu_ms:.2f} ms (+ composite {comp_ms:.2f} ms)")
    print("-" * 64)
    print(f"Subtitle-ROI BG PSNR:  Before = {roi_psnr_before:.2f} dB  |  After = {roi_psnr_after:.2f} dB  (delta = {roi_psnr_after - roi_psnr_before:+.2f} dB)")
    print(f"Full-frame BG PSNR:    Before = {full_psnr_before:.2f} dB  |  After = {full_psnr_after:.2f} dB  (delta = {full_psnr_after - full_psnr_before:+.2f} dB)")
    print(f"Subtitle Glyph PSNR:   Before = {glyph_psnr_before:.2f} dB  |  After = {glyph_psnr_after:.2f} dB  (delta = {glyph_psnr_after - glyph_psnr_before:+.2f} dB)")
    print(f"Saved comparison PNG:  {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
