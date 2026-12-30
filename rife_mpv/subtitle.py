"""Unified full-res subpixel alpha-matte hardsub engine: detection, verification, clean-flow inpainting, and compositing."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import SUB_PREP_CACHE_MAX, SUB_RAW_CACHE_MAX

_PIL_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
_VOID3 = np.dtype((np.void, 3))


@dataclass
class PreparedSub:
    fy0: int
    fy1: int
    fx0: int
    fx1: int
    gy: np.ndarray        # 1D int32 local y indices inside [fy0:fy1, fx0:fx1] for Zone 1 verbatim copy
    gx: np.ndarray        # 1D int32 local x indices
    ry: np.ndarray        # 1D int32 local y indices for Zone 2 dark rim/shadow (where a_rim > 2)
    rx: np.ndarray        # 1D int32 local x indices
    a_rim: np.ndarray     # 1D uint8 alpha (0..255) at (ry, rx)
    obs_rim: np.ndarray   # 1D bool background observability (Y_B >= 24) at (ry, rx)
    alpha_u8: np.ndarray  # 2D uint8 (bh, bw) full-res dark rim alpha inside [fy0:fy1, fx0:fx1]
    obs_b: np.ndarray     # 2D bool (bh, bw) Y_B >= 24 inside [fy0:fy1, fx0:fx1]
    f_ol: np.ndarray      # shape (3,) uint8 estimated outline ink color (0,0,0 for black outlines)
    mode: str = "outlined"  # "outlined" (Path A) or "soft" (Path B / outline-free / soft-shadow)
    version: int = 1        # Monotonic revision id for GPU encode cache invalidation
    by: Optional[np.ndarray] = None        # 1D int32 Zone 2a bright AA indices (mode="soft")
    bx: Optional[np.ndarray] = None        # 1D int32 Zone 2a bright AA indices (mode="soft")
    ab_rim: Optional[np.ndarray] = None    # 1D uint8 bright AA alpha (0..255)
    obs_br_rim: Optional[np.ndarray] = None  # 1D bool bright AA observability (Y_fg - Y_B >= 32)
    alpha_b_u8: Optional[np.ndarray] = None  # 2D uint8 (bh, bw) full-res bright AA alpha
    obs_br: Optional[np.ndarray] = None    # 2D bool (bh, bw) Y_fg - Y_B >= 32
    f_fg: Optional[np.ndarray] = None      # shape (3,) uint8 foreground ink color (mode="soft")


RawSubResult = Tuple[Optional[np.ndarray], Optional[np.ndarray], List[Tuple[int, int, int, int]]]
PreparedSubResult = Tuple[np.ndarray, np.ndarray, Optional[PreparedSub]]


def detect_letterbox_bar_h(frame_u8: np.ndarray) -> int:
    """Detect symmetric top+bottom black letterbox bars in pixels (even-aligned), or 0."""
    out_h = frame_u8.shape[1]
    max_bar = int(out_h * 0.18)
    if max_bar < 16:
        return 0
    sub_top = frame_u8[0, :max_bar, ::8, :]
    sub_bot = frame_u8[0, out_h - max_bar : out_h, ::8, :]
    top_blk = (sub_top.max(axis=2) < 18).mean(axis=1) >= 0.96
    bot_blk = (sub_bot.max(axis=2) < 18).mean(axis=1) >= 0.96

    top_non = np.flatnonzero(~top_blk)
    top_h = int(top_non[0]) if top_non.size else max_bar
    bot_non = np.flatnonzero(~bot_blk[::-1])
    bot_h = int(bot_non[0]) if bot_non.size else max_bar

    bar_h = min(top_h, bot_h)
    if bar_h < 16 or abs(top_h - bot_h) > max(4, bar_h // 8):
        return 0
    # Confirm active interior is not a fade-to-black frame
    mid = frame_u8[0, bar_h : out_h - bar_h : 8, ::16, :]
    if mid.size == 0 or int(mid.max()) <= 35:
        return 0
    return bar_h & ~1


def compute_subtitle_roi(
    out_h: int, out_w: int, tile_h: int, bar_h: int = 0
) -> Tuple[int, int, int, int, int]:
    """Compute subtitle tile split row and even-aligned 2-line bottom ROI (y0, y1, x0, x1).

    When symmetric letterbox bars are present (bar_h > 0), shifts y0 upward proportionally
    above the bottom letterbox bar while preserving y1 so subs straddling the bar stay covered.
    """
    sub_row_start = min(tile_h - 1, max(1, int(round((out_h * 0.82) / 64.0))))
    base_y0 = int(out_h * 0.70) & ~1
    if bar_h > 0 and (out_h - 2 * bar_h) >= 64:
        act_h = out_h - 2 * bar_h
        y0 = min(base_y0, max(bar_h, int(bar_h + act_h * 0.70)) & ~1)
    else:
        y0 = base_y0
    y1 = min(out_h, int(round(out_h * 0.99)) & ~1)
    x0 = int(out_w * 0.03) & ~1
    x1 = min(out_w, int(round(out_w * 0.97)) & ~1)
    return sub_row_start, y0, y1, x0, x1


def _dilate_1d_h(m: np.ndarray, r: int) -> np.ndarray:
    """Exact 1D horizontal binary dilation by radius r."""
    out = m.copy()
    w = m.shape[1]
    if w <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < w:
            tmp = out.copy()
            tmp[:, d:] |= out[:, :-d]
            tmp[:, :-d] |= out[:, d:]
            out = tmp
        rem -= d
        step *= 2
    return out


def _dilate_1d_v(m: np.ndarray, r: int) -> np.ndarray:
    """Exact 1D vertical binary dilation by radius r."""
    out = m.copy()
    h = m.shape[0]
    if h <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < h:
            tmp = out.copy()
            tmp[d:, :] |= out[:-d, :]
            tmp[:-d, :] |= out[d:, :]
            out = tmp
        rem -= d
        step *= 2
    return out


def _dilate_box(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.copy()
    return _dilate_1d_v(_dilate_1d_h(m, r), r)


def _erode_box(m: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return m.copy()
    return ~_dilate_box(~m, r)


def _dilate_dir_left(m: np.ndarray, r: int) -> np.ndarray:
    """True at x if any m[x - r .. x] is True (dark to the LEFT)."""
    out = m.copy()
    w = m.shape[1]
    if w <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < w:
            tmp = out.copy()
            tmp[:, d:] |= out[:, :-d]
            out = tmp
        rem -= d
        step *= 2
    return out


def _dilate_dir_right(m: np.ndarray, r: int) -> np.ndarray:
    """True at x if any m[x .. x + r] is True (dark to the RIGHT)."""
    out = m.copy()
    w = m.shape[1]
    if w <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < w:
            tmp = out.copy()
            tmp[:, :-d] |= out[:, d:]
            out = tmp
        rem -= d
        step *= 2
    return out


def _dilate_dir_up(m: np.ndarray, r: int) -> np.ndarray:
    """True at y if any m[y - r .. y] is True (dark ABOVE)."""
    out = m.copy()
    h = m.shape[0]
    if h <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < h:
            tmp = out.copy()
            tmp[d:, :] |= out[:-d, :]
            out = tmp
        rem -= d
        step *= 2
    return out


def _dilate_dir_down(m: np.ndarray, r: int) -> np.ndarray:
    """True at y if any m[y .. y + r] is True (dark BELOW)."""
    out = m.copy()
    h = m.shape[0]
    if h <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < h:
            tmp = out.copy()
            tmp[:-d, :] |= out[d:, :]
            out = tmp
        rem -= d
        step *= 2
    return out


def _min_dir_left(arr: np.ndarray, r: int) -> np.ndarray:
    """1D sliding minimum over [x - r .. x] in O(log r) steps."""
    out = arr.copy()
    w = arr.shape[1]
    if w <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < w:
            tmp = out.copy()
            np.minimum(tmp[:, d:], out[:, :-d], out=tmp[:, d:])
            out = tmp
        rem -= d
        step *= 2
    return out


def _min_dir_right(arr: np.ndarray, r: int) -> np.ndarray:
    """1D sliding minimum over [x .. x + r] in O(log r) steps."""
    out = arr.copy()
    w = arr.shape[1]
    if w <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < w:
            tmp = out.copy()
            np.minimum(tmp[:, :-d], out[:, d:], out=tmp[:, :-d])
            out = tmp
        rem -= d
        step *= 2
    return out


def _min_dir_up(arr: np.ndarray, r: int) -> np.ndarray:
    """1D sliding minimum over [y - r .. y] in O(log r) steps."""
    out = arr.copy()
    h = arr.shape[0]
    if h <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < h:
            tmp = out.copy()
            np.minimum(tmp[d:, :], out[:-d, :], out=tmp[d:, :])
            out = tmp
        rem -= d
        step *= 2
    return out


def _min_dir_down(arr: np.ndarray, r: int) -> np.ndarray:
    """1D sliding minimum over [y .. y + r] in O(log r) steps."""
    out = arr.copy()
    h = arr.shape[0]
    if h <= 1 or r <= 0:
        return out
    step = 1
    rem = r
    while rem > 0:
        d = min(step, rem)
        if d < h:
            tmp = out.copy()
            np.minimum(tmp[:-d, :], out[d:, :], out=tmp[:-d, :])
            out = tmp
        rem -= d
        step *= 2
    return out


def _cmin_cmax(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fast uint8 channel-wise min and max (avoids slow NumPy axis=2 reductions)."""
    r, g, b = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    return np.minimum(np.minimum(r, g), b), np.maximum(np.maximum(r, g), b)


def _max_abs_diff_u8(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Fast uint8 channel-wise max(|p0 - p1|) without int16 3-channel allocation."""
    r0, g0, b0 = p0[:, :, 0], p0[:, :, 1], p0[:, :, 2]
    r1, g1, b1 = p1[:, :, 0], p1[:, :, 1], p1[:, :, 2]
    dr = np.maximum(r0, r1) - np.minimum(r0, r1)
    dg = np.maximum(g0, g1) - np.minimum(g0, g1)
    db = np.maximum(b0, b1) - np.minimum(b0, b1)
    return np.maximum(np.maximum(dr, dg), db)


def _bt601_luma_u8(rgb: np.ndarray) -> np.ndarray:
    """Compute integer BT.601 luma Y (uint8) from (H, W, 3) RGB uint8."""
    return (
        (
            77 * rgb[:, :, 0].astype(np.uint16)
            + 150 * rgb[:, :, 1].astype(np.uint16)
            + 29 * rgb[:, :, 2].astype(np.uint16)
            + 128
        )
        >> 8
    ).astype(np.uint8)


def _bilateral_luma_peak(y_u8: np.ndarray, r_c: int, dy_thresh: int) -> np.ndarray:
    """True where pixel exceeds both horizontal OR both vertical local minima by >= dy_thresh.

    Because each sliding minimum includes y_u8 itself, (y_u8 - min_dir) never underflows uint8.
    """
    h_peak = ((y_u8 - _min_dir_left(y_u8, r_c)) >= dy_thresh) & ((y_u8 - _min_dir_right(y_u8, r_c)) >= dy_thresh)
    v_peak = ((y_u8 - _min_dir_up(y_u8, r_c)) >= dy_thresh) & ((y_u8 - _min_dir_down(y_u8, r_c)) >= dy_thresh)
    return h_peak | v_peak


def _mean_h_run_width(mask: np.ndarray) -> float:
    """Mean horizontal run width (in grid pixels) of True runs inside mask."""
    total_px = int(mask.sum())
    if total_px == 0:
        return 0.0
    if mask.shape[1] <= 1:
        return float(total_px)
    starts = int(mask[:, 0].sum()) + int((mask[:, 1:] & (~mask[:, :-1])).sum())
    return total_px / max(1, starts)


def _is_valid_text_chunk(
    sub_t: np.ndarray,
    sby0: int,
    max_band_h: int,
    gs: float,
    min_runs: int,
    min_px: int,
    min_aspect: float = 1.5,
    min_med_runs: float = 2.0,
    allow_p75_fallback: bool = True,
    max_mrw_scale: float = 3.5,
    max_mrw_cap: float = 99.0,
    min_bh: int = 4,
) -> Tuple[bool, int, int]:
    """Validate single-line or 2-line subtitle chunk geometry on the detection grid.

    Rejects foreground anime art (hands, sleeves, clothing folds) via four principled rules:
      1. Top-ROI clipping: chunks touching the top edge of the bottom ROI (sby0 <= 2) enter
         from the main frame rather than sitting as bottom subtitles.
      2. Aspect & stroke-width bounds: text chunks are wider than tall and have thin glyph
         strokes relative to resolution-normalized grid scale gs = (out_h / sub_step) / 360.
      3. Consistent horizontal stroke density: active rows must carry sustained runs rather
         than a 1-row fold spike.
      4. Tall-band multi-line structure: chunks taller than one text line (> 32 * gs) must
         exhibit true 2-line aspect (>= 2.5) and high stroke density (max_runs >= 10,
         med_runs >= 4.0 or p75_runs >= 10.0).
    """
    sbh, bw = sub_t.shape
    if sby0 <= 2 or sbh < min_bh or sbh > max_band_h * 2 + 16 or bw <= 1:
        return False, 0, 0
    sub_px = int(sub_t.sum())
    if sub_px < min_px:
        return False, 0, 0
    asp = bw / float(sbh)
    if asp < min_aspect:
        return False, 0, 0
    runs_t = (sub_t[:, 1:] & (~sub_t[:, :-1])).sum(axis=1)
    max_r = int(runs_t.max())
    if max_r < min_runs:
        return False, 0, 0
    r_act = sub_t.any(axis=1)
    act_runs = runs_t[r_act]
    if act_runs.size == 0:
        return False, 0, 0
    med_r = float(np.median(act_runs))
    mean_r = float(act_runs.mean())
    p75_r = float(np.percentile(act_runs, 75))
    if mean_r < 1.8:
        return False, 0, 0
    if med_r < min_med_runs and (not allow_p75_fallback or p75_r < 6.0):
        return False, 0, 0
    max_single_h = int(round(32.0 * gs))
    if sbh > max_single_h:
        if asp < 2.5 or max_r < 10 or (med_r < 4.0 and p75_r < 10.0):
            return False, 0, 0
    if _mean_h_run_width(sub_t) > min(max_mrw_cap, max_mrw_scale * gs):
        return False, 0, 0
    return True, sub_px, max_r


def _classify_sub_mode(
    patch_h: np.ndarray,
    core_h: np.ndarray,
    added_frac: float = 0.0,
) -> str:
    """Classify subtitle as 'outlined' (classic solid black outline) vs 'soft' (outline-free/soft-shadow).

    Crops strictly to core_h's tight bounding box (~0.15ms) and guarantees classic black-outlined
    anime subtitles take the bit-identical 'outlined' path while outline-free and soft-bordered
    subtitles use the dual-polarity 'soft' matte.
    """
    if added_frac >= 0.05:
        return "soft"
    ry = np.flatnonzero(core_h.any(axis=1))
    if ry.size == 0:
        return "soft"
    cx = np.flatnonzero(core_h.any(axis=0))
    if cx.size == 0:
        return "soft"
    h, w = core_h.shape
    y0 = max(0, int(ry[0]) - 6)
    y1 = min(h, int(ry[-1]) + 7)
    x0 = max(0, int(cx[0]) - 6)
    x1 = min(w, int(cx[-1]) + 7)

    c_sub = core_h[y0:y1, x0:x1]
    p_sub = patch_h[y0:y1, x0:x1, :]
    _, cmax = _cmin_cmax(p_sub)
    d1 = _dilate_box(c_sub, 1)
    ring = _dilate_box(d1, 1) & (~d1)
    if not ring.any():
        ring = d1 & (~c_sub)
    if not ring.any():
        return "outlined"
    if float((cmax[ring] < 55).mean()) < 0.65:
        return "soft"
    luma = _bt601_luma_u8(p_sub)
    d3 = _dilate_box(d1, 2)
    bg_ring = _dilate_box(d3, 2) & (~d3)
    near_br = _dilate_box((luma >= 75) & bg_ring, 4)
    r_br = ring & near_br
    if int(r_br.sum()) >= 20 and float((cmax[r_br] < 55).mean()) < 0.65:
        return "soft"
    return "outlined"


def _complete_same_band_soft(
    f0: np.ndarray,
    f1: Optional[np.ndarray],
    core0: np.ndarray,
    core1: Optional[np.ndarray],
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    out_h: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """Stage 2a: Recover outline-free glyphs & Hungarian accents dropped by Path A inside the same band.

    When a bright/gray moving object crosses part of an outline-free subtitle, Path A only detects
    the half over darker background. This runs inside Path A's vertically-expanded text band rows
    using white top-hat + bilateral local contrast + temporal staticity to recover missing clusters.
    """
    sub_step = 1 if out_h < 600 else 2
    s = out_h / 720.0
    core_u = (core0 | core1) if core1 is not None else core0
    act_rows = np.flatnonzero(core_u.any(axis=1))
    act_cols = np.flatnonzero(core_u.any(axis=0))
    if act_rows.size == 0 or act_cols.size == 0:
        return core0, core1, 0.0

    roi_h = core_u.shape[0]
    r_accent = max(4, int(round(6.0 * s / sub_step)))
    by0 = max(0, int(act_rows[0]) - r_accent)
    by1 = min(roi_h, int(act_rows[-1]) + r_accent + 1)
    bh_pa = max(1, int(act_rows[-1]) - int(act_rows[0]) + 1)

    p0 = f0[0, y0:y1:sub_step, x0:x1:sub_step, :][by0:by1, :, :]
    cmin0, cmax0 = _cmin_cmax(p0)
    ch0 = cmax0 - cmin0

    paired = f1 is not None
    w_th = 195 if paired else 205
    ch_th = 36 if paired else 30
    dy_th = 28 if paired else 38
    r_blob = 4 if out_h >= 900 else 3
    r_c = 6 if out_h >= 900 else 4

    white0 = (cmin0 > w_th) & (ch0 < ch_th)
    if int(white0.sum()) < 10:
        return core0, core1, 0.0

    cu_band = core_u[by0:by1, :]
    if paired:
        p1 = f1[0, y0:y1:sub_step, x0:x1:sub_step, :][by0:by1, :, :]
        cmin1, cmax1 = _cmin_cmax(p1)
        white1 = (cmin1 > w_th) & ((cmax1 - cmin1) < ch_th)
        static_w = white0 & white1 & (_max_abs_diff_u8(p0, p1) <= 14)
        c_both = (core0[by0:by1, :] & core1[by0:by1, :]) if core1 is not None else cu_band
        # Fast exit on classic black-outlined subs where all static white strokes are already in core0 & core1
        if int((static_w & (~c_both)).sum()) < 4:
            return core0, core1, 0.0
        big0 = _dilate_box(_erode_box(white0, r_blob), r_blob + 1)
        big1 = _dilate_box(_erode_box(white1, r_blob), r_blob + 1)
        static_thin = static_w & (~big0) & (~big1)
        if int((static_thin & (~c_both)).sum()) < 4:
            return core0, core1, 0.0
        y0_l = _bt601_luma_u8(p0)
        y1_l = _bt601_luma_u8(p1)
        peak = static_thin & _bilateral_luma_peak(y0_l, r_c, dy_th) & _bilateral_luma_peak(y1_l, r_c, dy_th)
        if not peak.any():
            return core0, core1, 0.0
        cand_all = static_thin & _dilate_box(peak, 2)
    else:
        if int((white0 & (~cu_band)).sum()) < 4:
            return core0, core1, 0.0
        big0 = _dilate_box(_erode_box(white0, r_blob), r_blob + 1)
        thin0 = white0 & (~big0)
        if int((thin0 & (~cu_band)).sum()) < 4:
            return core0, core1, 0.0
        y0_l = _bt601_luma_u8(p0)
        peak = thin0 & _bilateral_luma_peak(y0_l, r_c, dy_th)
        if not peak.any():
            return core0, core1, 0.0
        cand_all = thin0 & _dilate_box(peak, 1)

    cand = cand_all & (~cu_band)

    # Cross-frame recovery: when Path A kept a static letter in one frame but dropped it
    # in the partner frame (e.g. moving gray cuff crossing the trailing letter/period),
    # transfer those static-verified pixels into the partner frame.
    xfer0 = np.zeros_like(cu_band)
    xfer1 = np.zeros_like(cu_band)
    if core1 is not None:
        c0_b = core0[by0:by1, :]
        c1_b = core1[by0:by1, :]
        xfer0 = (c1_b & (~c0_b)) & cand_all
        xfer1 = (c0_b & (~c1_b)) & cand_all

    add_band = np.zeros_like(cu_band)
    if cand.any():
        y_pa = float(y0_l[cu_band].mean())
        cidx = np.flatnonzero(cand.any(axis=0))
        if cidx.size > 0:
            csplits = np.flatnonzero(np.diff(cidx) > 28) + 1
            max_gap = max(36, int(round(3.5 * bh_pa)))
            pa_min_x, pa_max_x = int(act_cols[0]), int(act_cols[-1])

            for cgrp in np.split(cidx, csplits):
                cx0, cx1 = int(cgrp[0]), int(cgrp[-1]) + 1
                sub_b = cand[:, cx0:cx1]
                sub_px = int(sub_b.sum())
                if sub_px < 4:
                    continue

                # Horizontal distance from this candidate cluster to Path A text
                if cx1 < pa_min_x:
                    dist = pa_min_x - cx1
                elif cx0 > pa_max_x:
                    dist = cx0 - pa_max_x
                else:
                    dist = 0
                if dist > max_gap:
                    continue

                y_vals = y0_l[:, cx0:cx1][sub_b]
                ch_vals = ch0[:, cx0:cx1][sub_b]
                if abs(float(y_vals.mean()) - y_pa) >= 25.0:
                    continue
                if float(np.percentile(ch_vals, 90)) >= 30.0:
                    continue

                sub_rows = np.flatnonzero(sub_b.any(axis=1))
                sub_bh = int(sub_rows[-1]) - int(sub_rows[0]) + 1
                sub_bw = cx1 - cx0
                if sub_bh > bh_pa + 2 * r_accent:
                    continue

                # Overlapping/immediately adjacent pixels (accents, serifs, trailing punctuation)
                if dist <= 10:
                    if _mean_h_run_width(sub_b) <= 6.0:
                        add_band[:, cx0:cx1] |= sub_b
                    continue

                # External missing word / phrase cluster on the same baseline
                fill = sub_px / max(1, sub_bh * sub_bw)
                runs = int((sub_b[:, 1:] & (~sub_b[:, :-1])).sum(axis=1).max()) if sub_bw > 1 else 0
                min_ext_px = 14 if paired else 28
                min_ext_runs = 2 if paired else 4
                if (
                    sub_px >= min_ext_px
                    and runs >= min_ext_runs
                    and 0.04 <= fill <= 0.55
                    and _mean_h_run_width(sub_b) <= 5.5
                ):
                    add_band[:, cx0:cx1] |= sub_b

    added_new = int(add_band.sum())
    xfer_px = int(xfer0.sum()) + int(xfer1.sum())
    if added_new == 0 and xfer_px == 0:
        return core0, core1, 0.0

    orig_px = max(1, int(core_u.sum()))
    added_frac = (added_new + xfer_px) / float(orig_px)
    out0 = core0.copy()
    out0[by0:by1, :] |= add_band | xfer0
    if core1 is not None:
        out1: Optional[np.ndarray] = core1.copy()
        out1[by0:by1, :] |= add_band | xfer1
    else:
        out1 = None
    return out0, out1, added_frac


def detect_pair_soft_sub_core(
    f0: np.ndarray,
    f1: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    out_h: int,
) -> Optional[np.ndarray]:
    """Stage 2b: Standalone pairwise outline-free / soft-shadow subtitle detector.

    Runs only when Path A returned None. Combines white top-hat + bilateral local contrast
    + temporal staticity + strict typography band filtering for zero false positives.
    """
    if y1 - y0 < 16 or x1 - x0 < 16:
        return None
    sub_step = 1 if out_h < 600 else 2
    early_step = sub_step * 2

    # Ultra-fast coarse-grid white check (~0.03ms exit on dark/non-white scenes)
    pq0 = f0[0, y0:y1:early_step, x0:x1:early_step, :]
    if not ((pq0[:, :, 0] > 200) & (pq0[:, :, 1] > 200) & (pq0[:, :, 2] > 200)).any():
        return None
    pq1 = f1[0, y0:y1:early_step, x0:x1:early_step, :]
    if not ((pq1[:, :, 0] > 200) & (pq1[:, :, 1] > 200) & (pq1[:, :, 2] > 200)).any():
        return None

    p0 = f0[0, y0:y1:sub_step, x0:x1:sub_step, :]
    p1 = f1[0, y0:y1:sub_step, x0:x1:sub_step, :]
    cmin0, cmax0 = _cmin_cmax(p0)
    ch0 = cmax0 - cmin0
    white0 = (cmin0 > 200) & (ch0 < 34)
    if int(white0.sum()) < 35:
        return None
    cmin1, cmax1 = _cmin_cmax(p1)
    white1 = (cmin1 > 200) & ((cmax1 - cmin1) < 34)
    if int(white1.sum()) < 35:
        return None

    dt = _max_abs_diff_u8(p0, p1)
    static_w = white0 & white1 & (dt <= 14)
    if int(static_w.sum()) < 35:
        return None

    r_blob = 4 if out_h >= 900 else 3
    big0 = _dilate_box(_erode_box(white0, r_blob), r_blob + 1)
    big1 = _dilate_box(_erode_box(white1, r_blob), r_blob + 1)
    thin0 = white0 & (~big0)
    thin1 = white1 & (~big1)
    thin = static_w & thin0 & thin1
    if int(thin.sum()) < 35:
        return None

    y0_l = _bt601_luma_u8(p0)
    y1_l = _bt601_luma_u8(p1)
    r_c = 6 if out_h >= 900 else 4
    peak = thin & _bilateral_luma_peak(y0_l, r_c, 28) & _bilateral_luma_peak(y1_l, r_c, 28)
    if int(peak.sum()) < 25:
        return None
    core = thin & _dilate_box(peak, 2)

    idx = np.flatnonzero(core.any(axis=1))
    if idx.size == 0:
        return None
    splits = np.flatnonzero(np.diff(idx) > 6) + 1
    out_core = np.zeros_like(core)
    max_band_h = 46 if out_h >= 900 else 34
    min_px = 45 if out_h >= 600 else 30
    gs = (out_h / float(sub_step)) / 360.0
    kept_any = False

    for grp in np.split(idx, splits):
        by0, by1 = int(grp[0]), int(grp[-1]) + 1
        if by1 - by0 < 5:
            continue
        band = core[by0:by1, :]
        cidx = np.flatnonzero(band.any(axis=0))
        if cidx.size == 0:
            continue
        for cgrp in np.split(cidx, np.flatnonzero(np.diff(cidx) > 28) + 1):
            cx0, cx1 = int(cgrp[0]), int(cgrp[-1]) + 1
            bw = cx1 - cx0
            sub_b = band[:, cx0:cx1]
            sy = np.flatnonzero(sub_b.any(axis=1))
            if sy.size == 0:
                continue
            sby0, sby1 = by0 + int(sy[0]), by0 + int(sy[-1]) + 1
            sbh = sby1 - sby0
            sub_t = core[sby0:sby1, cx0:cx1]
            ok, sub_px, _ = _is_valid_text_chunk(
                sub_t,
                sby0,
                max_band_h=max_band_h,
                gs=gs,
                min_runs=5,
                min_px=min_px,
                min_aspect=1.8,
                min_med_runs=2.0,
                allow_p75_fallback=False,
                max_mrw_scale=3.5,
                max_mrw_cap=5.5,
                min_bh=5,
            )
            if not ok:
                continue
            fill = sub_px / float(sbh * bw)
            if not (0.05 <= fill <= 0.48):
                continue
            yv = y0_l[sby0:sby1, cx0:cx1][sub_t]
            chv = ch0[sby0:sby1, cx0:cx1][sub_t]
            dtv = dt[sby0:sby1, cx0:cx1][sub_t]
            if float(yv.mean()) < 210.0 or float(yv.std()) >= 24.0:
                continue
            if float(np.percentile(chv, 90)) >= 26.0 or float(np.median(dtv)) > 5.0:
                continue
            t0_box = thin0[sby0:sby1, cx0:cx1]
            t1_box = thin1[sby0:sby1, cx0:cx1]
            iou = int((t0_box & t1_box).sum()) / max(1, int((t0_box | t1_box).sum()))
            if iou < 0.70:
                continue
            out_core[sby0:sby1, cx0:cx1] |= sub_t
            kept_any = True

    return out_core if kept_any else None


def detect_single_frame_soft_strict(
    frame_u8: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    out_h: int,
) -> Optional[np.ndarray]:
    """Strict single-frame outline-free detector for appear-frame transitions only."""
    if y1 - y0 < 16 or x1 - x0 < 16:
        return None
    sub_step = 1 if out_h < 600 else 2
    early_step = sub_step * 2
    pq = frame_u8[0, y0:y1:early_step, x0:x1:early_step, :]
    if not ((pq[:, :, 0] > 215) & (pq[:, :, 1] > 215) & (pq[:, :, 2] > 215)).any():
        return None

    p = frame_u8[0, y0:y1:sub_step, x0:x1:sub_step, :]
    cmin, cmax = _cmin_cmax(p)
    ch = cmax - cmin
    white = (cmin > 212) & (ch < 26)
    if int(white.sum()) < 60:
        return None
    r_blob = 4 if out_h >= 900 else 3
    thin = white & (~_dilate_box(_erode_box(white, r_blob), r_blob + 1))
    if int(thin.sum()) < 60:
        return None

    yl = _bt601_luma_u8(p)
    r_c = 6 if out_h >= 900 else 4
    peak = thin & _bilateral_luma_peak(yl, r_c, 36)
    if int(peak.sum()) < 50:
        return None
    core = thin & _dilate_box(peak, 2)

    idx = np.flatnonzero(core.any(axis=1))
    if idx.size == 0:
        return None
    out_core = np.zeros_like(core)
    max_band_h = 46 if out_h >= 900 else 34
    gs = (out_h / float(sub_step)) / 360.0
    kept_any = False
    for grp in np.split(idx, np.flatnonzero(np.diff(idx) > 6) + 1):
        by0, by1 = int(grp[0]), int(grp[-1]) + 1
        if by1 - by0 < 6:
            continue
        band = core[by0:by1, :]
        cidx = np.flatnonzero(band.any(axis=0))
        if cidx.size == 0:
            continue
        for cgrp in np.split(cidx, np.flatnonzero(np.diff(cidx) > 28) + 1):
            cx0, cx1 = int(cgrp[0]), int(cgrp[-1]) + 1
            bw = cx1 - cx0
            sub_b = band[:, cx0:cx1]
            sy = np.flatnonzero(sub_b.any(axis=1))
            if sy.size == 0:
                continue
            sby0, sby1 = by0 + int(sy[0]), by0 + int(sy[-1]) + 1
            sbh = sby1 - sby0
            sub_t = core[sby0:sby1, cx0:cx1]
            ok, sub_px, _ = _is_valid_text_chunk(
                sub_t,
                sby0,
                max_band_h=max_band_h,
                gs=gs,
                min_runs=7,
                min_px=80,
                min_aspect=2.5,
                min_med_runs=3.0,
                allow_p75_fallback=False,
                max_mrw_scale=3.3,
                max_mrw_cap=5.0,
                min_bh=6,
            )
            if not ok:
                continue
            fill = sub_px / float(sbh * bw)
            if not (0.06 <= fill <= 0.44):
                continue
            yv = yl[sby0:sby1, cx0:cx1][sub_t]
            chv = ch[sby0:sby1, cx0:cx1][sub_t]
            if float(yv.mean()) < 225.0 or float(yv.std()) >= 16.0:
                continue
            if float(np.percentile(chv, 90)) >= 20.0:
                continue
            out_core[sby0:sby1, cx0:cx1] |= sub_t
            kept_any = True
    return out_core if kept_any else None


def detect_single_frame_sub_core(
    frame_u8: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    out_h: int,
    strict: bool = False,
) -> RawSubResult:
    """Zero-false-positive, high-recall single-frame 2-line outlined subtitle detector.

    Returns (core_h, dark_shadow_h, bands) on detection-grid ROI coordinates
    (stride 2 for out_h >= 600, stride 1 for out_h < 600), or (None, None, []).
    """
    if y1 - y0 < 16 or x1 - x0 < 16:
        return None, None, []

    sub_step = 1 if out_h < 600 else 2
    early_step = sub_step * 2

    # 0. Ultra-fast coarse-grid early exit (~0.03ms on non-white scenes)
    pq = frame_u8[0, y0:y1:early_step, x0:x1:early_step, :]
    if not ((pq[:, :, 0] > 205) & (pq[:, :, 1] > 205) & (pq[:, :, 2] > 205)).any():
        return None, None, []

    patch_h = frame_u8[0, y0:y1:sub_step, x0:x1:sub_step, :]
    r, g, b = patch_h[:, :, 0], patch_h[:, :, 1], patch_h[:, :, 2]
    cmin = np.minimum(np.minimum(r, g), b)
    cmax = np.maximum(np.maximum(r, g), b)
    chroma = cmax - cmin

    w_th = 212 if strict else 205
    ch_th = 34 if strict else 40
    d_th = 85 if strict else 90

    white = (cmin > w_th) & (chroma < ch_th)
    if int(white.sum()) < 25:
        return None, None, []
    dark = cmax < d_th
    if int(dark.sum()) < 40:
        return None, None, []

    # 1. Eliminate large solid white surfaces (bright foreground cloth, snow, sky, clouds)
    r_blob = 4 if out_h >= 900 else 3
    big_white = _dilate_box(_erode_box(white, r_blob), r_blob + 1)
    thin_white = white & (~big_white)
    if int(thin_white.sum()) < 25:
        return None, None, []

    # 2. Double-sided dark outline bracketing (sandwich seed) + local stroke recovery
    r_sand = 6 if out_h >= 900 else 4
    h_sand = _dilate_dir_left(dark, r_sand) & _dilate_dir_right(dark, r_sand)
    v_sand = _dilate_dir_up(dark, r_sand) & _dilate_dir_down(dark, r_sand)
    seed = thin_white & (h_sand | v_sand)
    if int(seed.sum()) < 20:
        return None, None, []
    near_dark = _dilate_box(dark, 4 if out_h >= 900 else 3)
    core = thin_white & _dilate_box(seed, 3) & near_dark

    # 3. Horizontal text-band segmentation + isolated-speck rejection
    idx = np.flatnonzero(core.any(axis=1))
    if idx.size == 0:
        return None, None, []
    splits = np.flatnonzero(np.diff(idx) > 6) + 1
    groups = np.split(idx, splits)

    out_core = np.zeros_like(core)
    kept_bands: List[Tuple[int, int, int, int]] = []
    min_runs = 5 if strict else 3
    min_px = 60 if strict else 30
    max_band_h = 52 if out_h >= 900 else 38
    gs = (out_h / float(sub_step)) / 360.0

    for grp in groups:
        by0, by1 = int(grp[0]), int(grp[-1]) + 1
        if by1 - by0 < 4:
            continue
        band = core[by0:by1, :]
        runs_per_row = (band[:, 1:] & (~band[:, :-1])).sum(axis=1)
        if int(runs_per_row.max()) < min_runs or int(band.sum()) < min_px:
            continue
        cidx = np.flatnonzero(band.any(axis=0))
        csplits = np.flatnonzero(np.diff(cidx) > 28) + 1
        band_clean = np.zeros_like(band)
        valid_any = False
        band_max_runs = 0
        for cgrp in np.split(cidx, csplits):
            cx0, cx1 = int(cgrp[0]), int(cgrp[-1]) + 1
            sub_b = band[:, cx0:cx1]
            sy = np.flatnonzero(sub_b.any(axis=1))
            if sy.size == 0:
                continue
            sby0, sby1 = by0 + int(sy[0]), by0 + int(sy[-1]) + 1
            sub_t = core[sby0:sby1, cx0:cx1]
            ok, _, sub_runs = _is_valid_text_chunk(
                sub_t,
                sby0,
                max_band_h=max_band_h,
                gs=gs,
                min_runs=min_runs,
                min_px=min_px,
                min_aspect=1.5,
                min_med_runs=2.0,
                allow_p75_fallback=True,
                max_mrw_scale=3.5,
                min_bh=4,
            )
            if ok:
                band_clean[sby0 - by0 : sby1 - by0, cx0:cx1] |= sub_t
                valid_any = True
                if sub_runs > band_max_runs:
                    band_max_runs = sub_runs
        if valid_any:
            out_core[by0:by1, :] |= band_clean
            ky = np.flatnonzero(band_clean.any(axis=1))
            kept_bands.append((by0 + int(ky[0]), by0 + int(ky[-1]) + 1, int(band_clean.sum()), band_max_runs))

    if not kept_bands:
        return None, None, []
    dark_shadow = cmax < 85
    return out_core, dark_shadow, kept_bands


def prepare_clean_subtitle_frame(
    frame_u8: np.ndarray,
    core_h: np.ndarray,
    dark_shadow_h: Optional[np.ndarray],
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    out_h: int,
    out_w: int,
    mode: str = "outlined",
    version: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Optional[PreparedSub]]:
    """Steps 1-3: Full-res geodesic core + punctuation recovery, thickness-adaptive shell
    (mode='outlined') or razor-tight dual-polarity matte (mode='soft'), phase-exact half-res
    sparse IDW + 4-pass Jacobi clean plate, scalar-luma alpha matte, and GPU Formula B mask.
    """
    _ = dark_shadow_h  # Full-res outline/shadow shell is extracted directly at native resolution
    s = out_h / 720.0
    sub_step = 1 if out_h < 600 else 2
    is_soft = mode == "soft"

    ry_h = np.flatnonzero(core_h.any(axis=1))
    cx_h = np.flatnonzero(core_h.any(axis=0))
    if ry_h.size == 0 or cx_h.size == 0:
        return frame_u8.copy(), np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

    # Step 1: Tight resolution-scaled bbox (extra horizontal pad for trailing em-dash / punctuation;
    # extra vertical pad in soft mode for tall Hungarian diacritics)
    pad_y_h = max(10, int(round(10 * s))) if is_soft else max(8, int(round(8 * s)))
    pad_x_h = max(22, int(round(24 * s)))
    by0 = max(0, int(ry_h[0]) - pad_y_h)
    by1 = min(core_h.shape[0], (out_h - y0) // sub_step, int(ry_h[-1]) + pad_y_h + 1)
    bx0 = max(0, int(cx_h[0]) - pad_x_h)
    bx1 = min(core_h.shape[1], (out_w - x0) // sub_step, int(cx_h[-1]) + pad_x_h + 1)
    if by1 <= by0 or bx1 <= bx0:
        return frame_u8.copy(), np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

    if sub_step == 2:
        fy0 = (y0 + by0 * 2) & ~1
        fy1 = (y0 + by1 * 2) & ~1
        fx0 = (x0 + bx0 * 2) & ~1
        fx1 = (x0 + bx1 * 2) & ~1
    else:
        fy0 = max(y0, (y0 + by0) & ~1)
        fy1 = min(y0 + core_h.shape[0], out_h, (y0 + by1 + 1) & ~1) & ~1
        fx0 = max(x0, (x0 + bx0) & ~1)
        fx1 = min(x0 + core_h.shape[1], out_w, (x0 + bx1 + 1) & ~1) & ~1
    bh, bw = fy1 - fy0, fx1 - fx0
    h_h, w_h = bh >> 1, bw >> 1
    if h_h <= 0 or w_h <= 0:
        return frame_u8.copy(), np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

    fp = frame_u8[0, fy0:fy1, fx0:fx1, :]
    r_f, g_f, b_f = fp[:, :, 0], fp[:, :, 1], fp[:, :, 2]
    cmin = np.minimum(np.minimum(r_f, g_f), b_f)
    cmax = np.maximum(np.maximum(r_f, g_f), b_f)
    chroma = cmax - cmin

    if sub_step == 2:
        core_up = np.repeat(np.repeat(core_h[by0 : by0 + h_h, bx0 : bx0 + w_h], 2, axis=0), 2, axis=1)
    else:
        core_up = core_h[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]

    if is_soft:
        white_f = (cmin > 175) & (chroma < 48)
        r_blob_f = max(5, int(round(5 * s))) if out_h >= 720 else max(3, int(round(5 * s)))
        big_white_f = _dilate_box(_erode_box(white_f, r_blob_f), r_blob_f + 2)
        thin_white_f = white_f & (~big_white_f)

        core_f = core_up & thin_white_f
        n_geo = max(3, int(round(3 * s)))
        for _ in range(n_geo):
            core_f = _dilate_box(core_f, 1) & thin_white_f

        # Soft diacritic & punctuation recovery (accents, dots, commas, em-dashes) without dark_95
        r_up_f = max(12, int(round(12 * s)))
        r_dn_f = max(5, int(round(5 * s)))
        r_near_h = max(36, int(round(36 * s))) if out_h >= 720 else max(16, int(round(36 * s)))
        band_rows = (_dilate_dir_down(core_up, r_up_f) | _dilate_dir_up(core_up, r_dn_f)).any(axis=1)[:, None]
        near_text = _dilate_1d_h(_dilate_dir_down(core_up, r_up_f) | _dilate_dir_up(core_up, r_dn_f), r_near_h) & band_rows
        cand_punct = (cmin > 185) & (chroma < 42) & (~core_f) & (~big_white_f) & near_text
        if cand_punct.any():
            y_f_u8 = _bt601_luma_u8(fp)
            r_cf = max(6, int(round(8 * s)))
            cand_punct &= _bilateral_luma_peak(y_f_u8, r_cf, 24)
            if cand_punct.any():
                punct_grow = cand_punct
                for _ in range(2):
                    punct_grow = _dilate_box(punct_grow, 1) & thin_white_f
                core_f |= punct_grow

        if not core_f.any():
            return frame_u8.copy(), np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

        # Razor-tight soft clean-plate mask (NEVER chases dark_95 background features!)
        r_aa = max(1, int(round(1.5 * s)))
        r_sh = max(2, int(round(2.0 * s)))
        r_inp = max(3, int(round(3.0 * s)))
        m_inpaint = _dilate_box(core_f, r_inp)
        valid_f = ~_dilate_box(m_inpaint, max(1, int(round(1.0 * s))))
        m_glyph = (_erode_box(core_f, 1) & (cmin > 205)) | (core_f & (cmin > 225) & (chroma < 32))
        if not m_glyph.any():
            m_glyph = core_f
        m_ol_min = m_glyph  # unused in soft mode
        dark_95 = cmax < 95  # unused in soft mode
    else:
        white_f = (cmin > 180) & (chroma < 48)
        dark_95 = cmax < 95

        # Full-res geodesic dilation inside white_f (and dark-outline-bracketed subpixel strokes <720p)
        core_f = core_up & white_f
        if out_h >= 720:
            n_geo = max(2, int(round(2 * s)))
            for _ in range(n_geo):
                core_f = _dilate_box(core_f, 1) & white_f
        else:
            dark_ol = cmax < 45
            sub_sand = (
                (_dilate_dir_left(dark_ol, 3) & _dilate_dir_right(dark_ol, 3))
                | (_dilate_dir_up(dark_ol, 3) & _dilate_dir_down(dark_ol, 3))
            )
            white_sub = white_f | ((cmin > 130) & (chroma < 48) & sub_sand)
            for _ in range(6):
                core_f = _dilate_box(core_f, 1) & white_sub

        # Thin punctuation / em-dash / accent recovery (handles 2px-tall subpixel horizontal strokes
        # skipped by half-res [::2,::2] sampling without picking up bright background surfaces)
        if out_h >= 720:
            r_band_v = max(4, int(round(4 * s)))
            r_near_v = max(8, int(round(8 * s)))
            r_near_h = max(36, int(round(36 * s)))
            r_v = max(4, int(round(5 * s)))
            r_v_touch = max(2, int(round(2 * s)))
            r_h = max(28, int(round(32 * s)))
            r_blob_f = max(5, int(round(5 * s)))
        else:
            r_band_v = max(2, int(round(4 * s)))
            r_near_v = max(4, int(round(8 * s)))
            r_near_h = max(16, int(round(36 * s)))
            r_v = max(3, int(round(5 * s)))
            r_v_touch = max(1, int(round(2 * s)))
            r_h = max(14, int(round(32 * s)))
            r_blob_f = max(3, int(round(5 * s)))

        band_rows = _dilate_1d_v(core_up, r_band_v).any(axis=1)[:, None]
        near_text = (
            _dilate_1d_h(_dilate_1d_v(core_up, r_near_v), r_near_h)
            & band_rows
        )
        if out_h >= 720:
            cand_punct = (cmin > 185) & (chroma < 45) & (~core_f) & near_text
        else:
            cand_punct = (
                (((cmin > 185) & (chroma < 45)) | ((cmin > 140) & (chroma < 45) & sub_sand))
                & (~core_f)
                & near_text
            )
        if cand_punct.any():
            v_brack = (
                _dilate_dir_up(dark_95, r_v)
                & _dilate_dir_down(dark_95, r_v)
                & _dilate_1d_v(dark_95, r_v_touch)
            )
            if out_h >= 720:
                cand_punct &= v_brack
            else:
                cand_punct &= v_brack | sub_sand
            if cand_punct.any():
                h_brack = _dilate_dir_left(dark_95, r_h) & _dilate_dir_right(dark_95, r_h)
                cand_punct &= h_brack
                if cand_punct.any():
                    big_white_f = _dilate_box(_erode_box(white_f, r_blob_f), r_blob_f + 2)
                    white_punct = cand_punct & (~big_white_f)
                    if white_punct.any():
                        punct_grow = white_punct
                        grow_mask = white_f if out_h >= 720 else white_sub
                        grow_steps = 2 if out_h >= 720 else 4
                        for _ in range(grow_steps):
                            punct_grow = _dilate_box(punct_grow, 1) & grow_mask & (~big_white_f)
                        core_f |= punct_grow

        if not core_f.any():
            return frame_u8.copy(), np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

        # Step 2: Thickness-adaptive full-res outline + drop-shadow shell
        if out_h >= 720:
            r_inner_aa = max(1, int(round(1 * s)))
            r_glyph = max(2, int(round(2 * s)))
            r_ol_min = max(3, int(round(3 * s)))
            r_step = max(2, int(round(2 * s)))
            r_valid = max(2, int(round(2 * s)))
        else:
            r_inner_aa = max(1, int(round(1 * s)))
            r_glyph = max(1, int(round(2 * s)))
            r_ol_min = max(2, int(round(3 * s)))
            r_step = max(1, int(round(2 * s)))
            r_valid = max(1, int(round(2 * s)))

        d_inner = _dilate_box(core_f, r_inner_aa)
        d_glyph = _dilate_box(d_inner, r_glyph - r_inner_aa)
        d_ol = _dilate_box(d_glyph, r_ol_min - r_glyph)

        m_glyph = d_inner | (d_glyph & dark_95)
        m_ol_min = m_glyph | (d_ol & dark_95)
        m_solid = m_ol_min | (_dilate_box(m_ol_min, r_step) & dark_95)
        m_solid = m_solid | (_dilate_box(m_solid, r_step) & (cmax < 45))
        m_inpaint = _dilate_box(m_solid, r_inner_aa)
        valid_f = ~_dilate_box(m_inpaint, r_valid - r_inner_aa)
        r_aa = 1
        r_sh = 2

    # Step 3: Phase-exact half-res sparse 4-directional IDW + 4-pass Jacobi clean plate
    valid_h = (
        valid_f[0::2, 0::2]
        & valid_f[1::2, 0::2]
        & valid_f[0::2, 1::2]
        & valid_f[1::2, 1::2]
    )
    m_inp_h0 = (
        m_inpaint[0::2, 0::2]
        | m_inpaint[1::2, 0::2]
        | m_inpaint[0::2, 1::2]
        | m_inpaint[1::2, 1::2]
    )
    if h_h >= 1 and w_h >= 1:
        non_inp_h = ~m_inp_h0
        valid_h[0, :] |= non_inp_h[0, :]
        valid_h[-1, :] |= non_inp_h[-1, :]
        valid_h[:, 0] |= non_inp_h[:, 0]
        valid_h[:, -1] |= non_inp_h[:, -1]
    if not valid_h.any():
        valid_h = ~m_inp_h0
    if not valid_h.any():
        valid_h = np.zeros_like(m_inp_h0)
        valid_h[0, :] = True
        valid_h[-1, :] = True
        valid_h[:, 0] = True
        valid_h[:, -1] = True

    p_u16 = (
        fp[0::2, 0::2, :].astype(np.uint16)
        + fp[1::2, 0::2, :]
        + fp[0::2, 1::2, :]
        + fp[1::2, 1::2, :]
        + 2
    ) >> 2
    p_f = p_u16.astype(np.float32)

    fill_h = ~valid_h
    rec = p_f.copy()
    fy_all, fx_all = np.nonzero(fill_h)
    if fy_all.size:
        rows = np.arange(h_h, dtype=np.int32)[:, None]
        cols = np.arange(w_h, dtype=np.int32)[None, :]
        idx_u = np.maximum.accumulate(np.where(valid_h, rows, -1), axis=0)[fy_all, fx_all]
        idx_d = np.minimum.accumulate(np.where(valid_h, rows, h_h)[::-1], axis=0)[::-1][fy_all, fx_all]
        idx_l = np.maximum.accumulate(np.where(valid_h, cols, -1), axis=1)[fy_all, fx_all]
        idx_r = np.minimum.accumulate(np.where(valid_h, cols, w_h)[:, ::-1], axis=1)[:, ::-1][fy_all, fx_all]

        hu = idx_u >= 0
        hd = idx_d < h_h
        hl = idx_l >= 0
        hr = idx_r < w_h

        cu = p_f[np.where(hu, idx_u, 0), fx_all]
        cd = p_f[np.where(hd, idx_d, h_h - 1), fx_all]
        cl = p_f[fy_all, np.where(hl, idx_l, 0)]
        cr = p_f[fy_all, np.where(hr, idx_r, w_h - 1)]

        du = np.maximum(fy_all - idx_u, 1).astype(np.float32)
        dd = np.maximum(idx_d - fy_all, 1).astype(np.float32)
        dl = np.maximum(fx_all - idx_l, 1).astype(np.float32)
        dr = np.maximum(idx_r - fx_all, 1).astype(np.float32)

        wu = np.where(hu, 1.0 / (du * du), 0.0)
        wd = np.where(hd, 1.0 / (dd * dd), 0.0)
        wl = np.where(hl, 1.0 / (dl * dl), 0.0)
        wr = np.where(hr, 1.0 / (dr * dr), 0.0)
        wsum = wu + wd + wl + wr
        ok = wsum > 0.0
        inv_w = np.where(ok, 1.0 / np.where(ok, wsum, 1.0), 0.0)

        blended = (
            cu * (wu * inv_w)[:, None]
            + cd * (wd * inv_w)[:, None]
            + cl * (wl * inv_w)[:, None]
            + cr * (wr * inv_w)[:, None]
        )
        rec[fy_all, fx_all] = np.where(ok[:, None], blended, p_f[fy_all, fx_all])

        # 4-pass Jacobi harmonic diffusion strictly inside masked pixels
        if h_h >= 3 and w_h >= 3:
            inner = (fy_all > 0) & (fy_all < h_h - 1) & (fx_all > 0) & (fx_all < w_h - 1)
            iy = fy_all[inner]
            ix = fx_all[inner]
            if iy.size:
                rec_flat = rec.reshape(h_h * w_h, 3)
                idx_flat = (iy * w_h + ix).astype(np.intp)
                for _ in range(4):
                    rec_flat[idx_flat] = 0.25 * (
                        rec_flat[idx_flat - w_h]
                        + rec_flat[idx_flat + w_h]
                        + rec_flat[idx_flat - 1]
                        + rec_flat[idx_flat + 1]
                    )

    rec_h_u8 = np.clip(rec + 0.5, 0, 255).astype(np.uint8)
    rec_u8 = np.ascontiguousarray(Image.fromarray(rec_h_u8).resize((bw, bh), _PIL_BILINEAR))

    # Scalar BT.601 luma Y_B on clean plate
    y_b = (
        (
            77 * rec_u8[:, :, 0].astype(np.uint16)
            + 150 * rec_u8[:, :, 1].astype(np.uint16)
            + 29 * rec_u8[:, :, 2].astype(np.uint16)
            + 128
        )
        >> 8
    ).astype(np.int16)
    obs_b = y_b >= 24

    if is_soft:
        f_ol = np.zeros(3, dtype=np.uint8)
        fg_px = fp[m_glyph]
        f_fg_med = np.median(fg_px, axis=0) if fg_px.size else np.array([252.0, 252.0, 252.0])
        f_fg = np.clip(f_fg_med + 0.5, 220, 255).astype(np.uint8)
        y_fg = int((77 * int(f_fg[0]) + 150 * int(f_fg[1]) + 29 * int(f_fg[2]) + 128) >> 8)

        obs_br = (y_fg - y_b) >= 32
        alpha_b_u8 = np.zeros((bh, bw), dtype=np.uint8)
        alpha_u8 = np.zeros((bh, bw), dtype=np.uint8)

        # Zone 2a: Bright AA + thin serif rim
        aa_cand = _dilate_box(core_f, r_aa + 1) & (~m_glyph) & (~valid_f)
        ay, ax = np.nonzero(aa_cand)
        if ay.size:
            yb_a = y_b[ay, ax].astype(np.int32)
            yi_a = (
                (
                    77 * r_f[ay, ax].astype(np.uint16)
                    + 150 * g_f[ay, ax].astype(np.uint16)
                    + 29 * b_f[ay, ax].astype(np.uint16)
                    + 128
                )
                >> 8
            ).astype(np.int32)
            diff_b = yi_a - yb_a
            denom_b = np.maximum(y_fg - yb_a, 16)
            raw_ab = (diff_b * 255 + (denom_b >> 1)) // denom_b
            ab = np.where(diff_b > 4, np.clip(raw_ab, 0, 255), 0).astype(np.uint8)
            alpha_b_u8[ay, ax] = ab

        # Zone 2b: Subtle soft dark shadow / micro-border tightly around strokes
        sh_cand = _dilate_box(core_f, r_sh) & (~m_glyph) & (~valid_f)
        sy, sx = np.nonzero(sh_cand)
        if sy.size:
            yb_s = y_b[sy, sx].astype(np.int32)
            yi_s = (
                (
                    77 * r_f[sy, sx].astype(np.uint16)
                    + 150 * g_f[sy, sx].astype(np.uint16)
                    + 29 * b_f[sy, sx].astype(np.uint16)
                    + 128
                )
                >> 8
            ).astype(np.int32)
            diff_d = yb_s - yi_s
            denom_d = np.maximum(yb_s - 2, 16)
            ad = np.clip(((diff_d - 3) * 255 + (denom_d >> 1)) // denom_d, 0, 255).astype(np.uint8)
            alpha_u8[sy, sx] = ad

        m_inpaint_final = m_inpaint
        # Copy clean plate strictly inside m_inpaint_final
        fc = frame_u8.copy()
        dst_sub = fc[0, fy0:fy1, fx0:fx1, :]
        if dst_sub.strides[2] == 1 and dst_sub.strides[1] == 3 and rec_u8.flags.c_contiguous:
            np.copyto(
                dst_sub.view(_VOID3).squeeze(-1),
                rec_u8.view(_VOID3).squeeze(-1),
                where=m_inpaint_final,
            )
        else:
            np.copyto(dst_sub, rec_u8, where=m_inpaint_final[:, :, None])

        # GPU Formula B disocclusion mask at half-res
        m_inp_h = (
            m_inpaint_final[0::2, 0::2]
            | m_inpaint_final[1::2, 0::2]
            | m_inpaint_final[0::2, 1::2]
            | m_inpaint_final[1::2, 1::2]
        )
        m_gpu_box = _dilate_box(m_inp_h, 1)
        gpu_m = np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8)
        gpu_m[0, 0, fy0 >> 1 : fy1 >> 1, fx0 >> 1 : fx1 >> 1] = m_gpu_box.astype(np.uint8) * 255

        gy, gx = np.nonzero(m_glyph)
        by_i, bx_i = np.nonzero(aa_cand & (alpha_b_u8 > 2))
        ab_rim = alpha_b_u8[by_i, bx_i]
        obs_br_rim = obs_br[by_i, bx_i]
        # Mark Zone 1 glyphs opaque (255) in bright AA cross-frame table to prevent 1px-shift holes
        alpha_b_u8[m_glyph] = 255

        ry, rx = np.nonzero(sh_cand & (alpha_u8 > 2))
        a_rim = alpha_u8[ry, rx]
        obs_rim = obs_b[ry, rx]

        prep = PreparedSub(
            fy0=fy0,
            fy1=fy1,
            fx0=fx0,
            fx1=fx1,
            gy=gy.astype(np.int32),
            gx=gx.astype(np.int32),
            ry=ry.astype(np.int32),
            rx=rx.astype(np.int32),
            a_rim=a_rim,
            obs_rim=obs_rim,
            alpha_u8=alpha_u8,
            obs_b=obs_b,
            f_ol=f_ol,
            mode="soft",
            version=version,
            by=by_i.astype(np.int32),
            bx=bx_i.astype(np.int32),
            ab_rim=ab_rim,
            obs_br_rim=obs_br_rim,
            alpha_b_u8=alpha_b_u8,
            obs_br=obs_br,
            f_fg=f_fg,
        )
        return fc, gpu_m, prep

    # Estimate outline ink color f_ol from ol_ring (pure black fast path for standard anime subs)
    ol_ring = m_ol_min & (~m_glyph) & dark_95
    f_ol = np.zeros(3, dtype=np.uint8)
    y_ol = 0
    if ol_ring.any():
        ol_px = fp[ol_ring]
        if float(ol_px.mean()) >= 10.0:
            ol_med = np.median(ol_px, axis=0)
            if float(ol_med.mean()) >= 10.0:
                f_ol = np.clip(ol_med + 0.5, 0, 255).astype(np.uint8)
                y_ol = int((77 * int(f_ol[0]) + 150 * int(f_ol[1]) + 29 * int(f_ol[2]) + 128) >> 8)

    rim_cand = (~valid_f) & (~m_glyph)
    alpha_u8 = np.zeros((bh, bw), dtype=np.uint8)
    m_inpaint_final = m_inpaint
    rc_y, rc_x = np.nonzero(rim_cand)
    if rc_y.size:
        yb_r = y_b[rc_y, rc_x].astype(np.int32)
        yi_r = (
            (
                77 * r_f[rc_y, rc_x].astype(np.uint16)
                + 150 * g_f[rc_y, rc_x].astype(np.uint16)
                + 29 * b_f[rc_y, rc_x].astype(np.uint16)
                + 128
            )
            >> 8
        ).astype(np.int32)
        diff_r = yb_r - yi_r
        d_r = np.maximum(yb_r - y_ol - 2, 8)
        a_r = np.clip(((diff_r - 2) * 255 + (d_r >> 1)) // d_r, 0, 255).astype(np.uint8)
        alpha_u8[rc_y, rc_x] = a_r

        force_solid = m_ol_min & (~m_glyph) & (cmax < 35)
        alpha_u8[force_solid] = 255

        extra_r = (a_r > 20) & (diff_r > 10)
        if extra_r.any():
            m_inpaint_final = m_inpaint.copy()
            m_inpaint_final[rc_y[extra_r], rc_x[extra_r]] = True

    # Copy clean plate strictly inside m_inpaint_final (zero leftover dark caps)
    fc = frame_u8.copy()
    dst_sub = fc[0, fy0:fy1, fx0:fx1, :]
    if dst_sub.strides[2] == 1 and dst_sub.strides[1] == 3 and rec_u8.flags.c_contiguous:
        np.copyto(
            dst_sub.view(_VOID3).squeeze(-1),
            rec_u8.view(_VOID3).squeeze(-1),
            where=m_inpaint_final,
        )
    else:
        np.copyto(dst_sub, rec_u8, where=m_inpaint_final[:, :, None])

    # GPU Formula B disocclusion mask at half-res
    m_inp_h = (
        m_inpaint_final[0::2, 0::2]
        | m_inpaint_final[1::2, 0::2]
        | m_inpaint_final[0::2, 1::2]
        | m_inpaint_final[1::2, 1::2]
    )
    m_gpu_box = _dilate_box(m_inp_h, 1)
    gpu_m = np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8)
    gpu_m[0, 0, fy0 >> 1 : fy1 >> 1, fx0 >> 1 : fx1 >> 1] = m_gpu_box.astype(np.uint8) * 255

    # Pre-index Zone 1 verbatim glyph pixels and Zone 2 subpixel alpha-matte rim pixels
    gy, gx = np.nonzero(m_glyph)
    ry, rx = np.nonzero(rim_cand & (alpha_u8 > 2))
    a_rim = alpha_u8[ry, rx]
    obs_rim = obs_b[ry, rx]
    # Mark Zone 1 glyphs as opaque (255) in the 2D cross-frame lookup table so a 1px glyph-edge
    # shift between adjacent frames never punches a zero-alpha hole into the inner outline.
    alpha_u8[m_glyph] = 255

    prep = PreparedSub(
        fy0=fy0,
        fy1=fy1,
        fx0=fx0,
        fx1=fx1,
        gy=gy.astype(np.int32),
        gx=gx.astype(np.int32),
        ry=ry.astype(np.int32),
        rx=rx.astype(np.int32),
        a_rim=a_rim,
        obs_rim=obs_rim,
        alpha_u8=alpha_u8,
        obs_b=obs_b,
        f_ol=f_ol,
        mode="outlined",
        version=version,
    )
    return fc, gpu_m, prep


def _stabilize_alpha(
    fy0: int,
    fy1: int,
    fx0: int,
    fx1: int,
    ly: np.ndarray,
    lx: np.ndarray,
    a_self: np.ndarray,
    o_self: np.ndarray,
    p_oth: PreparedSub,
    oth_alpha: np.ndarray,
    oth_obs: np.ndarray,
) -> np.ndarray:
    """Observability-gated temporal minimum across two PreparedSub lookup tables."""
    if p_oth.fy0 == fy0 and p_oth.fy1 == fy1 and p_oth.fx0 == fx0 and p_oth.fx1 == fx1:
        a_oth = oth_alpha[ly, lx]
        o_oth = oth_obs[ly, lx]
    else:
        o_bh = p_oth.fy1 - p_oth.fy0
        o_bw = p_oth.fx1 - p_oth.fx0
        oy = (fy0 - p_oth.fy0) + ly
        ox = (fx0 - p_oth.fx0) + lx
        in_b = (oy >= 0) & (oy < o_bh) & (ox >= 0) & (ox < o_bw)
        a_oth = np.zeros_like(a_self)
        o_oth = np.zeros_like(o_self)
        if in_b.any():
            oy_in = oy[in_b]
            ox_in = ox[in_b]
            a_oth[in_b] = oth_alpha[oy_in, ox_in]
            o_oth[in_b] = oth_obs[oy_in, ox_in]
    return np.where(
        o_self & o_oth,
        np.minimum(a_self, a_oth),
        np.where(o_self, a_self, np.where(o_oth, a_oth, np.maximum(a_self, a_oth))),
    )


def composite_verified_sub_inplace(
    out_u8: np.ndarray,
    f0: np.ndarray,
    f1: np.ndarray,
    frac: float,
    prep0: Optional[PreparedSub],
    prep1: Optional[PreparedSub],
    same_sub: bool,
) -> bool:
    """Step 4: Composite Zone 1 verbatim glyphs and Zone 2 observability-gated temporal alpha matte."""
    src_u8 = f0 if frac < 0.5 else f1
    p_self = prep0 if frac < 0.5 else prep1
    p_oth = prep1 if frac < 0.5 else prep0
    if p_self is None:
        return False

    fy0, fy1, fx0, fx1 = p_self.fy0, p_self.fy1, p_self.fx0, p_self.fx1
    dst = out_u8[0, fy0:fy1, fx0:fx1, :]
    src = src_u8[0, fy0:fy1, fx0:fx1, :]

    if p_self.mode == "soft":
        has_b = p_self.by is not None and p_self.by.size > 0
        if p_self.gy.size == 0 and p_self.ry.size == 0 and not has_b:
            return False
        can_pair = same_sub and p_oth is not None and p_oth.mode == "soft"

        # Zone 2b: Subtle soft dark shadow (apply before bright AA and Zone 1 core)
        if p_self.ry.size:
            if can_pair and p_oth is not None:
                a_d = _stabilize_alpha(
                    fy0, fy1, fx0, fx1, p_self.ry, p_self.rx,
                    p_self.a_rim, p_self.obs_rim, p_oth, p_oth.alpha_u8, p_oth.obs_b,
                )
            else:
                a_d = p_self.a_rim
            keep_d = a_d > 2
            if keep_d.any():
                ky = p_self.ry[keep_d]
                kx = p_self.rx[keep_d]
                ia16 = (255 - a_d[keep_d].astype(np.uint16))[:, None]
                d16 = dst[ky, kx].astype(np.uint16)
                dst[ky, kx] = ((ia16 * d16 + 128) // 255).astype(np.uint8)

        # Zone 2a: Bright AA & thin serif rim
        if (
            has_b
            and p_self.by is not None
            and p_self.bx is not None
            and p_self.ab_rim is not None
            and p_self.obs_br_rim is not None
            and p_self.f_fg is not None
        ):
            if can_pair and p_oth is not None and p_oth.alpha_b_u8 is not None and p_oth.obs_br is not None:
                a_b = _stabilize_alpha(
                    fy0, fy1, fx0, fx1, p_self.by, p_self.bx,
                    p_self.ab_rim, p_self.obs_br_rim, p_oth, p_oth.alpha_b_u8, p_oth.obs_br,
                )
            else:
                a_b = p_self.ab_rim
            keep_b = a_b > 2
            if keep_b.any():
                ky = p_self.by[keep_b]
                kx = p_self.bx[keep_b]
                a16 = a_b[keep_b].astype(np.uint16)[:, None]
                ia16 = 255 - a16
                d16 = dst[ky, kx].astype(np.uint16)
                fg16 = p_self.f_fg.astype(np.uint16)[None, :]
                dst[ky, kx] = ((ia16 * d16 + a16 * fg16 + 128) // 255).astype(np.uint8)

        # Zone 1: Verbatim opaque white glyph interior (drawn last so text stays razor sharp)
        if p_self.gy.size:
            dst[p_self.gy, p_self.gx] = src[p_self.gy, p_self.gx]
        return True

    if p_self.gy.size == 0 and p_self.ry.size == 0:
        return False

    # Zone 1: Verbatim full-res copy of white glyph core + inner solid outline
    if p_self.gy.size:
        dst[p_self.gy, p_self.gx] = src[p_self.gy, p_self.gx]

    # Zone 2: Observability-gated temporal subpixel alpha-matte blend on outer outline + drop shadow
    if p_self.ry.size:
        a_self = p_self.a_rim
        o_self = p_self.obs_rim
        if same_sub and p_oth is not None:
            a_stab = _stabilize_alpha(
                fy0, fy1, fx0, fx1, p_self.ry, p_self.rx,
                a_self, o_self, p_oth, p_oth.alpha_u8, p_oth.obs_b,
            )
        else:
            a_stab = a_self

        keep = a_stab > 2
        if keep.any():
            ky = p_self.ry[keep]
            kx = p_self.rx[keep]
            a16 = a_stab[keep].astype(np.uint16)[:, None]
            ia16 = 255 - a16
            d16 = dst[ky, kx].astype(np.uint16)
            if p_self.f_ol[0] == 0 and p_self.f_ol[1] == 0 and p_self.f_ol[2] == 0:
                dst[ky, kx] = ((ia16 * d16 + 128) // 255).astype(np.uint8)
            else:
                f_ol16 = p_self.f_ol.astype(np.uint16)[None, :]
                dst[ky, kx] = ((ia16 * d16 + a16 * f_ol16 + 128) // 255).astype(np.uint8)

    # Dark-to-bright transition recovery: when p_self had unobservable dark background pixels
    # (alpha <= 2 and ~obs_b) where p_oth observed a bright background with real rim alpha,
    # apply p_oth's measured alpha so outer drop-shadow/rim transitions stay smooth across frac=0.5.
    if same_sub and p_oth is not None and p_oth.ry.size and (not p_self.obs_b.all()):
        o_obs = p_oth.obs_rim
        if o_obs.any():
            sy = (p_oth.fy0 - fy0) + p_oth.ry[o_obs]
            sx = (p_oth.fx0 - fx0) + p_oth.rx[o_obs]
            s_bh, s_bw = p_self.alpha_u8.shape
            in_s = (sy >= 0) & (sy < s_bh) & (sx >= 0) & (sx < s_bw)
            if in_s.any():
                sy_i = sy[in_s]
                sx_i = sx[in_s]
                need = (p_self.alpha_u8[sy_i, sx_i] <= 2) & (~p_self.obs_b[sy_i, sx_i])
                if need.any():
                    ey = sy_i[need]
                    ex = sx_i[need]
                    ea = p_oth.a_rim[o_obs][in_s][need]
                    a16 = ea.astype(np.uint16)[:, None]
                    ia16 = 255 - a16
                    d16 = dst[ey, ex].astype(np.uint16)
                    if p_oth.f_ol[0] == 0 and p_oth.f_ol[1] == 0 and p_oth.f_ol[2] == 0:
                        dst[ey, ex] = ((ia16 * d16 + 128) // 255).astype(np.uint8)
                    else:
                        f_ol16 = p_oth.f_ol.astype(np.uint16)[None, :]
                        dst[ey, ex] = ((ia16 * d16 + a16 * f_ol16 + 128) // 255).astype(np.uint8)

    return True


class SubtitleTracker:
    """Dual-path (Path A Outlined + Path B Outline-Free/Soft-Shadow) temporal subtitle verifier
    with letterbox-aware ROI and cache-coherent per-frame detection & inpainting caches.
    """

    def __init__(self, out_h: int, out_w: int, y0: int, y1: int, x0: int, x1: int) -> None:
        self.out_h = out_h
        self.out_w = out_w
        self.y0 = y0
        self.y1 = y1
        self.x0 = x0
        self.x1 = x1
        self.zero_gpu_mask = np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8)
        self._raw_cache: "OrderedDict[int, RawSubResult]" = OrderedDict()
        self._strict_cache: "OrderedDict[int, bool]" = OrderedDict()
        self._soft_strict_cache: "OrderedDict[int, Optional[np.ndarray]]" = OrderedDict()
        self._verified_core: "OrderedDict[int, Tuple[np.ndarray, str]]" = OrderedDict()
        self._prep_cache: "OrderedDict[int, Tuple[PreparedSubResult, np.ndarray, str]]" = OrderedDict()
        self._prep_version = 0
        self._last_verified_fid = -1
        self._last_pair_key: Tuple[int, int] = (-1, -1)
        self._last_pair_res: Tuple[bool, bool, bool] = (False, False, False)
        self._lb_locked = False
        self._lb_bar_h = 0
        self._lb_seen = -1

    def _maybe_update_letterbox(self, frame: np.ndarray) -> None:
        """Detect symmetric letterbox bars once on the first two non-black frames."""
        if self._lb_locked:
            return
        # Skip pure fade-to-black frames before locking
        if int(frame[0, ::16, ::16, :].max()) <= 35:
            return
        bh = detect_letterbox_bar_h(frame)
        if bh == self._lb_seen:
            self._lb_locked = True
            if bh > 0 and bh != self._lb_bar_h:
                self._lb_bar_h = bh
                tile_h = (self.out_h + 63) // 64
                _, ny0, ny1, nx0, nx1 = compute_subtitle_roi(
                    self.out_h, self.out_w, tile_h, bar_h=bh
                )
                if ny0 != self.y0 or ny1 != self.y1 or nx0 != self.x0 or nx1 != self.x1:
                    self.y0, self.y1, self.x0, self.x1 = ny0, ny1, nx0, nx1
                    self._raw_cache.clear()
                    self._strict_cache.clear()
                    self._soft_strict_cache.clear()
                    self._verified_core.clear()
                    self._prep_cache.clear()
        else:
            self._lb_seen = bh

    def _store_verified(self, fid: int, core_h: np.ndarray, mode: str) -> None:
        self._verified_core[fid] = (core_h, mode)
        self._verified_core.move_to_end(fid)
        if len(self._verified_core) > SUB_RAW_CACHE_MAX:
            self._verified_core.popitem(last=False)

    def _classify_frame_mode(self, frame: np.ndarray, core_h: np.ndarray, added_frac: float) -> str:
        if added_frac >= 0.05:
            return "soft"
        sub_step = 1 if self.out_h < 600 else 2
        patch_h = frame[0, self.y0 : self.y1 : sub_step, self.x0 : self.x1 : sub_step, :]
        return _classify_sub_mode(patch_h, core_h, added_frac)

    def get_raw_sub(self, fid: int, frame: np.ndarray) -> RawSubResult:
        cached = self._raw_cache.get(fid)
        if cached is not None:
            self._raw_cache.move_to_end(fid)
            return cached
        res = detect_single_frame_sub_core(
            frame, self.y0, self.y1, self.x0, self.x1, self.out_h, strict=False
        )
        self._raw_cache[fid] = res
        if len(self._raw_cache) > SUB_RAW_CACHE_MAX:
            self._raw_cache.popitem(last=False)
        return res

    def passes_strict_sub(self, fid: int, frame: np.ndarray) -> bool:
        cached = self._strict_cache.get(fid)
        if cached is not None:
            self._strict_cache.move_to_end(fid)
            return cached
        c_s, _, _ = detect_single_frame_sub_core(
            frame, self.y0, self.y1, self.x0, self.x1, self.out_h, strict=True
        )
        ok = c_s is not None
        self._strict_cache[fid] = ok
        if len(self._strict_cache) > SUB_RAW_CACHE_MAX:
            self._strict_cache.popitem(last=False)
        return ok

    def get_strict_soft_sub(self, fid: int, frame: np.ndarray) -> Optional[np.ndarray]:
        if fid in self._soft_strict_cache:
            self._soft_strict_cache.move_to_end(fid)
            return self._soft_strict_cache[fid]
        res = detect_single_frame_soft_strict(
            frame, self.y0, self.y1, self.x0, self.x1, self.out_h
        )
        self._soft_strict_cache[fid] = res
        if len(self._soft_strict_cache) > SUB_RAW_CACHE_MAX:
            self._soft_strict_cache.popitem(last=False)
        return res

    def verify_subtitle_pair(
        self, fid0: int, f0: np.ndarray, fid1: int, f1: np.ndarray
    ) -> Tuple[bool, bool, bool]:
        pair_key = (fid0, fid1)
        if pair_key == self._last_pair_key:
            return self._last_pair_res

        self._maybe_update_letterbox(f0)
        if not self._lb_locked:
            self._maybe_update_letterbox(f1)

        core0, _, _ = self.get_raw_sub(fid0, f0)
        core1, _, _ = self.get_raw_sub(fid1, f1)

        if core0 is not None and core1 is not None:
            inter = int((core0 & core1).sum())
            union = int((core0 | core1).sum())
            min_c = min(int(core0.sum()), int(core1.sum()))
            if (inter / max(1, union)) >= 0.45 or (inter / max(1, min_c)) >= 0.60:
                c0_c, c1_c, added = _complete_same_band_soft(
                    f0, f1, core0, core1, self.y0, self.y1, self.x0, self.x1, self.out_h
                )
                assert c1_c is not None
                m0 = self._classify_frame_mode(f0, c0_c, added)
                m1 = self._classify_frame_mode(f1, c1_c, added)
                mode = "soft" if (m0 == "soft" or m1 == "soft") else "outlined"
                self._store_verified(fid0, c0_c, mode)
                self._store_verified(fid1, c1_c, mode)
                use0, use1, same_sub = True, True, True
                self._last_verified_fid = fid1
            else:
                use0 = fid0 == self._last_verified_fid
                if use0 and fid0 not in self._verified_core:
                    c0_s, _, add0 = _complete_same_band_soft(
                        f0, None, core0, None, self.y0, self.y1, self.x0, self.x1, self.out_h
                    )
                    self._store_verified(fid0, c0_s, self._classify_frame_mode(f0, c0_s, add0))
                use1 = self.passes_strict_sub(fid1, f1)
                if use1:
                    c1_s, _, add1 = _complete_same_band_soft(
                        f1, None, core1, None, self.y0, self.y1, self.x0, self.x1, self.out_h
                    )
                    self._store_verified(fid1, c1_s, self._classify_frame_mode(f1, c1_s, add1))
                same_sub = False
                self._last_verified_fid = fid1 if use1 else -1
        elif core0 is not None:
            # Check if f1 still holds the same outline-free subtitle over a bright background
            c_soft = detect_pair_soft_sub_core(
                f0, f1, self.y0, self.y1, self.x0, self.x1, self.out_h
            )
            matched_soft = False
            if c_soft is not None:
                inter_s = int((core0 & c_soft).sum())
                min_s = min(int(core0.sum()), int(c_soft.sum()))
                if (inter_s / max(1, min_s)) >= 0.35:
                    self._store_verified(fid0, core0 | c_soft, "soft")
                    self._store_verified(fid1, c_soft, "soft")
                    use0, use1, same_sub = True, True, True
                    self._last_verified_fid = fid1
                    matched_soft = True
            if not matched_soft:
                use0 = (fid0 == self._last_verified_fid) or self.passes_strict_sub(fid0, f0)
                if use0 and fid0 not in self._verified_core:
                    c0_s, _, add0 = _complete_same_band_soft(
                        f0, None, core0, None, self.y0, self.y1, self.x0, self.x1, self.out_h
                    )
                    self._store_verified(fid0, c0_s, self._classify_frame_mode(f0, c0_s, add0))
                use1, same_sub = False, False
                self._last_verified_fid = -1
        elif core1 is not None:
            # Check if f0 already held the same outline-free subtitle over a bright background
            c_soft = detect_pair_soft_sub_core(
                f0, f1, self.y0, self.y1, self.x0, self.x1, self.out_h
            )
            matched_soft = False
            if c_soft is not None:
                inter_s = int((core1 & c_soft).sum())
                min_s = min(int(core1.sum()), int(c_soft.sum()))
                if (inter_s / max(1, min_s)) >= 0.35:
                    self._store_verified(fid0, c_soft, "soft")
                    self._store_verified(fid1, core1 | c_soft, "soft")
                    use0, use1, same_sub = True, True, True
                    self._last_verified_fid = fid1
                    matched_soft = True
            if not matched_soft:
                use0 = (fid0 == self._last_verified_fid) and (fid0 in self._verified_core)
                use1 = self.passes_strict_sub(fid1, f1)
                if use1:
                    c1_s, _, add1 = _complete_same_band_soft(
                        f1, None, core1, None, self.y0, self.y1, self.x0, self.x1, self.out_h
                    )
                    self._store_verified(fid1, c1_s, self._classify_frame_mode(f1, c1_s, add1))
                same_sub = False
                self._last_verified_fid = fid1 if use1 else -1
        else:
            # Both frames missed Path A -> try Stage 2b standalone outline-free detector
            c_soft = detect_pair_soft_sub_core(
                f0, f1, self.y0, self.y1, self.x0, self.x1, self.out_h
            )
            if c_soft is not None:
                self._store_verified(fid0, c_soft, "soft")
                self._store_verified(fid1, c_soft, "soft")
                use0, use1, same_sub = True, True, True
                self._last_verified_fid = fid1
            else:
                use0 = (fid0 == self._last_verified_fid) and (fid0 in self._verified_core)
                c1_strict = self.get_strict_soft_sub(fid1, f1)
                if c1_strict is not None:
                    self._store_verified(fid1, c1_strict, "soft")
                    use1 = True
                    self._last_verified_fid = fid1
                else:
                    use1 = False
                    self._last_verified_fid = -1
                same_sub = False

        self._last_pair_key = pair_key
        self._last_pair_res = (use0, use1, same_sub)
        return use0, use1, same_sub

    def get_prepared_sub(
        self, fid: int, frame: np.ndarray, use_sub: bool
    ) -> Tuple[np.ndarray, np.ndarray, Optional[PreparedSub]]:
        if not use_sub:
            return frame, self.zero_gpu_mask, None

        ver = self._verified_core.get(fid)
        if ver is not None:
            core_h, mode = ver
            dark_h: Optional[np.ndarray] = None
        else:
            core_h, dark_h, _ = self.get_raw_sub(fid, frame)
            if core_h is None:
                return frame, self.zero_gpu_mask, None
            mode = self._classify_frame_mode(frame, core_h, 0.0)

        cached = self._prep_cache.get(fid)
        if cached is not None:
            cached_res, cached_core, cached_mode = cached
            if cached_mode == mode and cached_core.shape == core_h.shape:
                inter = int((cached_core & core_h).sum())
                union = int((cached_core | core_h).sum())
                if (inter / max(1, union)) >= 0.95:
                    self._prep_cache.move_to_end(fid)
                    return cached_res

        self._prep_version += 1
        res = prepare_clean_subtitle_frame(
            frame,
            core_h,
            dark_h,
            self.y0,
            self.y1,
            self.x0,
            self.x1,
            self.out_h,
            self.out_w,
            mode=mode,
            version=self._prep_version,
        )
        self._prep_cache[fid] = (res, core_h, mode)
        self._prep_cache.move_to_end(fid)
        if len(self._prep_cache) > SUB_PREP_CACHE_MAX:
            self._prep_cache.popitem(last=False)
        return res
