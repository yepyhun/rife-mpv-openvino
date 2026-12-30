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
    ry: np.ndarray        # 1D int32 local y indices for Zone 2 alpha-matte rim (where a_rim > 2)
    rx: np.ndarray        # 1D int32 local x indices
    a_rim: np.ndarray     # 1D uint8 alpha (0..255) at (ry, rx)
    obs_rim: np.ndarray   # 1D bool background observability (Y_B >= 24) at (ry, rx)
    alpha_u8: np.ndarray  # 2D uint8 (bh, bw) full-res rim alpha inside [fy0:fy1, fx0:fx1]
    obs_b: np.ndarray     # 2D bool (bh, bw) Y_B >= 24 inside [fy0:fy1, fx0:fx1]
    f_ol: np.ndarray      # shape (3,) uint8 estimated outline ink color (0,0,0 for black outlines)


RawSubResult = Tuple[Optional[np.ndarray], Optional[np.ndarray], List[Tuple[int, int, int, int]]]
PreparedSubResult = Tuple[np.ndarray, np.ndarray, Optional[PreparedSub]]


def compute_subtitle_roi(out_h: int, out_w: int, tile_h: int) -> Tuple[int, int, int, int, int]:
    """Compute subtitle tile split row and even-aligned 2-line bottom ROI (y0, y1, x0, x1)."""
    sub_row_start = min(tile_h - 1, max(1, int(round((out_h * 0.82) / 64.0))))
    y0 = int(out_h * 0.70) & ~1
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

    for grp in groups:
        by0, by1 = int(grp[0]), int(grp[-1]) + 1
        bh = by1 - by0
        if bh < 4 or bh > max_band_h * 2 + 16:
            continue
        band = core[by0:by1, :]
        runs_per_row = (band[:, 1:] & (~band[:, :-1])).sum(axis=1)
        max_runs = int(runs_per_row.max())
        px_cnt = int(band.sum())
        if max_runs < min_runs or px_cnt < min_px:
            continue
        cidx = np.flatnonzero(band.any(axis=0))
        csplits = np.flatnonzero(np.diff(cidx) > 28) + 1
        band_clean = np.zeros_like(band)
        valid_any = False
        for cgrp in np.split(cidx, csplits):
            cx0, cx1 = int(cgrp[0]), int(cgrp[-1]) + 1
            sub_b = band[:, cx0:cx1]
            sub_px = int(sub_b.sum())
            sub_runs = int((sub_b[:, 1:] & (~sub_b[:, :-1])).sum(axis=1).max()) if cx1 - cx0 > 1 else 0
            if sub_px >= min_px and sub_runs >= min_runs:
                band_clean[:, cx0:cx1] = sub_b
                valid_any = True
        if valid_any:
            out_core[by0:by1, :] |= band_clean
            kept_bands.append((by0, by1, int(band_clean.sum()), max_runs))

    if not kept_bands:
        return None, None, []
    dark_shadow = cmax < 85
    return out_core, dark_shadow, kept_bands


def prepare_clean_subtitle_frame(
    frame_u8: np.ndarray,
    core_h: np.ndarray,
    dark_shadow_h: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    out_h: int,
    out_w: int,
) -> Tuple[np.ndarray, np.ndarray, Optional[PreparedSub]]:
    """Steps 1-3: Full-res geodesic core + punctuation recovery, thickness-adaptive shell,
    phase-exact half-res sparse IDW + 4-pass Jacobi clean plate, scalar-luma exact alpha matte,
    and GPU Formula B disocclusion mask.
    """
    _ = dark_shadow_h  # Full-res outline/shadow shell is extracted directly at native resolution
    s = out_h / 720.0
    sub_step = 1 if out_h < 600 else 2

    ry_h = np.flatnonzero(core_h.any(axis=1))
    cx_h = np.flatnonzero(core_h.any(axis=0))
    if ry_h.size == 0 or cx_h.size == 0:
        return frame_u8.copy(), np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

    # Step 1: Tight resolution-scaled bbox (extra horizontal pad for trailing em-dash / punctuation)
    pad_y_h = max(8, int(round(8 * s)))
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

    # Scalar BT.601 luma Y_B on clean plate & Y_I sparsely on rim_cand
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
    )
    return fc, gpu_m, prep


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
    if p_self is None or (p_self.gy.size == 0 and p_self.ry.size == 0):
        return False

    fy0, fy1, fx0, fx1 = p_self.fy0, p_self.fy1, p_self.fx0, p_self.fx1
    dst = out_u8[0, fy0:fy1, fx0:fx1, :]
    src = src_u8[0, fy0:fy1, fx0:fx1, :]

    # Zone 1: Verbatim full-res copy of white glyph core + inner solid outline
    if p_self.gy.size:
        dst[p_self.gy, p_self.gx] = src[p_self.gy, p_self.gx]

    # Zone 2: Observability-gated temporal subpixel alpha-matte blend on outer outline + drop shadow
    if p_self.ry.size:
        a_self = p_self.a_rim
        o_self = p_self.obs_rim
        if same_sub and p_oth is not None:
            if (
                p_oth.fy0 == fy0
                and p_oth.fy1 == fy1
                and p_oth.fx0 == fx0
                and p_oth.fx1 == fx1
            ):
                a_oth = p_oth.alpha_u8[p_self.ry, p_self.rx]
                o_oth = p_oth.obs_b[p_self.ry, p_self.rx]
            else:
                o_bh = p_oth.fy1 - p_oth.fy0
                o_bw = p_oth.fx1 - p_oth.fx0
                oy = (fy0 - p_oth.fy0) + p_self.ry
                ox = (fx0 - p_oth.fx0) + p_self.rx
                in_b = (oy >= 0) & (oy < o_bh) & (ox >= 0) & (ox < o_bw)
                a_oth = np.zeros_like(a_self)
                o_oth = np.zeros_like(o_self)
                if in_b.any():
                    oy_in = oy[in_b]
                    ox_in = ox[in_b]
                    a_oth[in_b] = p_oth.alpha_u8[oy_in, ox_in]
                    o_oth[in_b] = p_oth.obs_b[oy_in, ox_in]
            a_stab = np.where(
                o_self & o_oth,
                np.minimum(a_self, a_oth),
                np.where(o_self, a_self, np.where(o_oth, a_oth, np.maximum(a_self, a_oth))),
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
    """Pairwise temporal subtitle verifier with per-frame LRU detection & inpainting caches."""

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
        self._prep_cache: "OrderedDict[int, PreparedSubResult]" = OrderedDict()
        self._last_verified_fid = -1
        self._last_pair_key: Tuple[int, int] = (-1, -1)
        self._last_pair_res: Tuple[bool, bool, bool] = (False, False, False)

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

    def verify_subtitle_pair(
        self, fid0: int, f0: np.ndarray, fid1: int, f1: np.ndarray
    ) -> Tuple[bool, bool, bool]:
        pair_key = (fid0, fid1)
        if pair_key == self._last_pair_key:
            return self._last_pair_res

        core0, _, _ = self.get_raw_sub(fid0, f0)
        core1, _, _ = self.get_raw_sub(fid1, f1)

        if core0 is not None and core1 is not None:
            inter = int((core0 & core1).sum())
            union = int((core0 | core1).sum())
            min_c = min(int(core0.sum()), int(core1.sum()))
            if (inter / max(1, union)) >= 0.45 or (inter / max(1, min_c)) >= 0.60:
                use0, use1, same_sub = True, True, True
                self._last_verified_fid = fid1
            else:
                use0 = fid0 == self._last_verified_fid
                use1 = self.passes_strict_sub(fid1, f1)
                same_sub = False
                self._last_verified_fid = fid1 if use1 else -1
        elif core0 is not None:
            use0 = (fid0 == self._last_verified_fid) or self.passes_strict_sub(fid0, f0)
            use1, same_sub = False, False
            self._last_verified_fid = -1
        elif core1 is not None:
            use0 = False
            use1 = self.passes_strict_sub(fid1, f1)
            same_sub = False
            self._last_verified_fid = fid1 if use1 else -1
        else:
            use0, use1, same_sub = False, False, False
            self._last_verified_fid = -1

        self._last_pair_key = pair_key
        self._last_pair_res = (use0, use1, same_sub)
        return use0, use1, same_sub

    def get_prepared_sub(
        self, fid: int, frame: np.ndarray, use_sub: bool
    ) -> Tuple[np.ndarray, np.ndarray, Optional[PreparedSub]]:
        if not use_sub:
            return frame, self.zero_gpu_mask, None
        cached = self._prep_cache.get(fid)
        if cached is not None:
            self._prep_cache.move_to_end(fid)
            return cached
        core_h, dark_h, _ = self.get_raw_sub(fid, frame)
        if core_h is None or dark_h is None:
            return frame, self.zero_gpu_mask, None
        res = prepare_clean_subtitle_frame(
            frame, core_h, dark_h, self.y0, self.y1, self.x0, self.x1, self.out_h, self.out_w
        )
        self._prep_cache[fid] = res
        if len(self._prep_cache) > SUB_PREP_CACHE_MAX:
            self._prep_cache.popitem(last=False)
        return res
