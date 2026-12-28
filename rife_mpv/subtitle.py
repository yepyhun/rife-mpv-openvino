"""3-stage hardsub protection: detection, temporal verification, clean-flow inpainting, and compositing."""

from __future__ import annotations

from collections import OrderedDict
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import SUB_PREP_CACHE_MAX, SUB_RAW_CACHE_MAX

_PIL_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")

RawSubResult = Tuple[Optional[np.ndarray], Optional[np.ndarray], List[Tuple[int, int, int, int]]]
PreparedSubResult = Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]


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

    Returns (core_h, dark_shadow_h, bands) at half-res ROI coordinates, or (None, None, []).
    """
    if y1 - y0 < 16 or x1 - x0 < 16:
        return None, None, []

    # 0. Ultra-fast quarter-res early exit (~0.03ms on non-white scenes)
    pq = frame_u8[0, y0:y1:4, x0:x1:4, :]
    if not ((pq[:, :, 0] > 205) & (pq[:, :, 1] > 205) & (pq[:, :, 2] > 205)).any():
        return None, None, []

    patch_h = frame_u8[0, y0:y1:2, x0:x1:2, :]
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Part B: Tight half-res 4-directional IDW + Jacobi Clean-Flow inpainting + GPU & composite masks.

    Inpaints ONLY inside the tight outline-hugging glyph mask `m_comp` so every real background
    pixel outside the letters (between words, between lines, and on static halves of mixed-motion
    shots) stays 100% untouched. The GPU Formula B disocclusion mask is dilated by 2 half-res px
    so moving backgrounds avoid bilinear outline fringes while static pixels blend unchanged real video.
    """
    r_comp_c = 3 if out_h >= 900 else 2
    r_comp_d = 4 if out_h >= 900 else 3

    # M_comp: tight outline + drop-shadow glyph mask (inpainted AND restored verbatim at composite time)
    m_comp = _dilate_box(core_h, r_comp_c) | (_dilate_box(core_h, r_comp_d) & dark_shadow_h)

    ry = np.flatnonzero(m_comp.any(axis=1))
    cx = np.flatnonzero(m_comp.any(axis=0))
    if ry.size == 0 or cx.size == 0:
        return frame_u8.copy(), np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), m_comp

    by0, by1 = max(0, int(ry[0]) - 4), min(m_comp.shape[0], int(ry[-1]) + 5)
    bx0, bx1 = max(0, int(cx[0]) - 4), min(m_comp.shape[1], int(cx[-1]) + 5)

    fy0, fy1 = y0 + by0 * 2, y0 + by1 * 2
    fx0, fx1 = x0 + bx0 * 2, x0 + bx1 * 2
    h, w = by1 - by0, bx1 - bx0

    # 2x2 box-averaged half-res patch (eliminates single-pixel aliasing & drop-shadow hits)
    fp = frame_u8[0, fy0:fy1, fx0:fx1, :]
    p_u16 = (
        fp[0::2, 0::2, :].astype(np.uint16)
        + fp[1::2, 0::2, :]
        + fp[0::2, 1::2, :]
        + fp[1::2, 1::2, :]
        + 2
    ) >> 2
    p_f = p_u16.astype(np.float32)

    sub_m = m_comp[by0:by1, bx0:bx1]
    valid = ~sub_m
    # Erode anchor by 1 half-res px so anti-aliased outline edge pixels don't seed into the fill
    valid_eff = ~_dilate_box(sub_m, 1)
    if h >= 1 and w >= 1:
        valid_eff[0, :] |= valid[0, :]
        valid_eff[-1, :] |= valid[-1, :]
        valid_eff[:, 0] |= valid[:, 0]
        valid_eff[:, -1] |= valid[:, -1]
    if not valid_eff.any():
        valid_eff = valid

    # 4-directional inverse-square-distance weighted fill (preserves horizontal, vertical & diagonal edges)
    rows = np.arange(h, dtype=np.int32)[:, None]
    cols = np.arange(w, dtype=np.int32)[None, :]
    flat = p_f.reshape(h * w, 3)

    idx_u = np.maximum.accumulate(np.where(valid_eff, rows, -1), axis=0)
    idx_d = np.minimum.accumulate(np.where(valid_eff, rows, h)[::-1], axis=0)[::-1]
    idx_l = np.maximum.accumulate(np.where(valid_eff, cols, -1), axis=1)
    idx_r = np.minimum.accumulate(np.where(valid_eff, cols, w)[:, ::-1], axis=1)[:, ::-1]

    hu, hd = idx_u >= 0, idx_d < h
    hl, hr = idx_l >= 0, idx_r < w

    cu = flat[np.where(hu, idx_u, 0) * w + cols]
    cd = flat[np.where(hd, idx_d, h - 1) * w + cols]
    cl = flat[rows * w + np.where(hl, idx_l, 0)]
    cr = flat[rows * w + np.where(hr, idx_r, w - 1)]

    du = np.maximum(rows - idx_u, 1).astype(np.float32)
    dd = np.maximum(idx_d - rows, 1).astype(np.float32)
    dl = np.maximum(cols - idx_l, 1).astype(np.float32)
    dr = np.maximum(idx_r - cols, 1).astype(np.float32)

    wu = np.where(hu, 1.0 / (du * du), 0.0)
    wd = np.where(hd, 1.0 / (dd * dd), 0.0)
    wl = np.where(hl, 1.0 / (dl * dl), 0.0)
    wr = np.where(hr, 1.0 / (dr * dr), 0.0)
    wsum = wu + wd + wl + wr
    ok = wsum > 0.0
    inv_w = np.where(ok, 1.0 / np.where(ok, wsum, 1.0), 0.0)

    rec = (
        cu * (wu * inv_w)[:, :, None]
        + cd * (wd * inv_w)[:, :, None]
        + cl * (wl * inv_w)[:, :, None]
        + cr * (wr * inv_w)[:, :, None]
    )
    fill_2d = ~valid_eff
    rec = np.where((fill_2d & ok)[:, :, None], rec, p_f)

    # 4-pass Jacobi harmonic diffusion strictly inside masked pixels
    if h >= 3 and w >= 3:
        fy_i, fx_i = np.nonzero(fill_2d[1:-1, 1:-1])
        if fy_i.size:
            fy_i = fy_i + 1
            fx_i = fx_i + 1
            for _ in range(4):
                rec[fy_i, fx_i, :] = 0.25 * (
                    rec[fy_i - 1, fx_i, :]
                    + rec[fy_i + 1, fx_i, :]
                    + rec[fy_i, fx_i - 1, :]
                    + rec[fy_i, fx_i + 1, :]
                )

    rec_u8 = np.clip(rec + 0.5, 0, 255).astype(np.uint8)
    r_full = np.ascontiguousarray(Image.fromarray(rec_u8).resize((w * 2, h * 2), _PIL_BILINEAR))

    fc = frame_u8.copy()
    if fc.flags.c_contiguous and (out_w & 1) == 0:
        half_w = out_w >> 1
        dst_6 = fc[0, fy0:fy1, :, :].reshape(h, 2, half_w, 6)[:, :, fx0 >> 1 : fx1 >> 1, :]
        src_6 = r_full.reshape(h, 2, w, 6)
        void6 = np.dtype((np.void, 6))
        dst_v6 = dst_6.view(void6).squeeze(-1)
        src_v6 = src_6.view(void6).squeeze(-1)
        np.copyto(dst_v6[:, 0, :], src_v6[:, 0, :], where=sub_m)
        np.copyto(dst_v6[:, 1, :], src_v6[:, 1, :], where=sub_m)
    else:
        m_full = np.repeat(np.repeat(sub_m, 2, axis=0), 2, axis=1)
        np.copyto(fc[0, fy0:fy1, fx0:fx1, :], r_full, where=m_full[:, :, None])

    m_gpu = _dilate_box(m_comp, 2)
    gpu_m = np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8)
    gpu_m[0, 0, y0 >> 1 : y1 >> 1, x0 >> 1 : x1 >> 1] = m_gpu.astype(np.uint8) * 255
    return fc, gpu_m, m_comp


def composite_verified_sub_inplace(
    out_u8: np.ndarray,
    src_u8: np.ndarray,
    comp_m: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> bool:
    """Composite crisp untouched subtitle glyphs from src_u8 onto out_u8 inside comp_m."""
    row_any = comp_m.any(axis=1)
    if not row_any.any():
        return False
    col_any = comp_m.any(axis=0)
    ry0 = max(0, int(np.argmax(row_any)) - 1)
    ry1 = min(comp_m.shape[0], len(row_any) - int(np.argmax(row_any[::-1])) + 1)
    cx0 = max(0, int(np.argmax(col_any)) - 1)
    cx1 = min(comp_m.shape[1], len(col_any) - int(np.argmax(col_any[::-1])) + 1)

    # 1-pass 3x3 box feather at half-res (values 0..9 uint8) for seamless edges around letters
    sub_m = comp_m[ry0:ry1, cx0:cx1].astype(np.uint8)
    pad = np.pad(sub_m, 1, mode="constant")
    hs = pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]
    s33 = hs[:-2, :] + hs[1:-1, :] + hs[2:, :]

    h_s = ry1 - ry0
    fy0, fy1 = y0 + ry0 * 2, y0 + ry1 * 2
    fx0, fx1 = x0 + cx0 * 2, x0 + cx1 * 2

    if out_u8.flags.c_contiguous and src_u8.flags.c_contiguous and (out_u8.shape[2] & 1) == 0:
        half_w = out_u8.shape[2] >> 1
        hx0, hx1 = fx0 >> 1, fx1 >> 1
        dst_6 = out_u8[0, fy0:fy1, :, :].reshape(h_s, 2, half_w, 6)[:, :, hx0:hx1, :]
        src_6 = src_u8[0, fy0:fy1, :, :].reshape(h_s, 2, half_w, 6)[:, :, hx0:hx1, :]

        full_m = s33 == 9
        void6 = np.dtype((np.void, 6))
        dst_v6 = dst_6.view(void6).squeeze(-1)
        src_v6 = src_6.view(void6).squeeze(-1)
        np.copyto(dst_v6[:, 0, :], src_v6[:, 0, :], where=full_m)
        np.copyto(dst_v6[:, 1, :], src_v6[:, 1, :], where=full_m)

        edge_y, edge_x = np.nonzero((s33 > 0) & (~full_m))
        if edge_y.size:
            a = s33[edge_y, edge_x][:, None].astype(np.uint16)
            ia = 9 - a
            for row_sub in (0, 1):
                s_px = src_6[edge_y, row_sub, edge_x, :].astype(np.uint16)
                d_px = dst_6[edge_y, row_sub, edge_x, :].astype(np.uint16)
                dst_6[edge_y, row_sub, edge_x, :] = ((s_px * a + d_px * ia + 4) // 9).astype(np.uint8)
    else:
        s_full = np.repeat(np.repeat(s33, 2, axis=0), 2, axis=1)
        dst = out_u8[0, fy0:fy1, fx0:fx1, :]
        src = src_u8[0, fy0:fy1, fx0:fx1, :]
        full_m = s_full == 9
        np.copyto(dst, src, where=full_m[:, :, None])
        edge_m = (s_full > 0) & (~full_m)
        if edge_m.any():
            a = s_full[edge_m][:, None].astype(np.uint16)
            dst[edge_m] = (
                (src[edge_m].astype(np.uint16) * a + dst[edge_m].astype(np.uint16) * (9 - a) + 4) // 9
            ).astype(np.uint8)
    return True


def has_subtitle_border_motion(
    f0: np.ndarray,
    f1: np.ndarray,
    core0: np.ndarray,
    core1: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    out_h: int,
) -> bool:
    """Detect real spatial background motion on the border ring around a static subtitle.

    Compensates both uniform per-channel multiplicative gain (gamma/dim/colored glow fades)
    and uniform per-channel additive shift (fade-from-black/white flashes) so static or
    brightness-fading scenes bypass destructive background inpainting.
    """
    core_u = core0 | core1
    ry = np.flatnonzero(core_u.any(axis=1))
    cx = np.flatnonzero(core_u.any(axis=0))
    if ry.size == 0 or cx.size == 0:
        return False

    r_inp = 5 if out_h >= 900 else 4
    pad = r_inp + 5
    by0 = max(0, int(ry[0]) - pad)
    by1 = min(core_u.shape[0], int(ry[-1]) + pad + 1)
    bx0 = max(0, int(cx[0]) - pad)
    bx1 = min(core_u.shape[1], int(cx[-1]) + pad + 1)

    sub_c = core_u[by0:by1, bx0:bx1]
    m_inp = _erode_box(_dilate_box(_dilate_box(sub_c, r_inp), 2), 2)
    border = _dilate_box(m_inp, 3) & (~m_inp)
    if not border.any():
        return False

    fy0, fy1 = y0 + by0 * 2, y0 + by1 * 2
    fx0, fx1 = x0 + bx0 * 2, x0 + bx1 * 2
    p0 = f0[0, fy0:fy1:2, fx0:fx1:2, :][border].astype(np.float32)
    p1 = f1[0, fy0:fy1:2, fx0:fx1:2, :][border].astype(np.float32)

    # Model 1: uniform per-channel multiplicative gain
    m0 = p0.mean(axis=0)
    m1 = p1.mean(axis=0)
    gain = np.clip((m1 + 1.0) / (m0 + 1.0), 0.25, 4.0)
    d_gain = np.abs(np.clip(p0 * gain, 0.0, 255.0) - p1).mean(axis=1)
    moving_gain = (float(d_gain.mean()) > 7.5) or (float((d_gain > 15.0).mean()) > 0.095)
    if not moving_gain:
        return False

    # Model 2: uniform per-channel additive shift
    delta = p1 - p0
    d_shift = np.abs(delta - delta.mean(axis=0)).mean(axis=1)
    return (float(d_shift.mean()) > 7.5) or (float((d_shift > 15.0).mean()) > 0.095)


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
        self._prep_cache: "OrderedDict[Tuple[int, int], PreparedSubResult]" = OrderedDict()
        self._last_verified_fid = -1
        self._last_pair_key: Tuple[int, int] = (-1, -1)
        self._last_pair_res: Tuple[bool, bool] = (False, False)
        self.last_pair_static_skip = False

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
    ) -> Tuple[bool, bool]:
        pair_key = (fid0, fid1)
        if pair_key == self._last_pair_key:
            return self._last_pair_res

        core0, _, _ = self.get_raw_sub(fid0, f0)
        core1, _, _ = self.get_raw_sub(fid1, f1)
        static_skip = False

        if core0 is not None and core1 is not None:
            inter = int((core0 & core1).sum())
            union = int((core0 | core1).sum())
            min_c = min(int(core0.sum()), int(core1.sum()))
            if (inter / max(1, union)) >= 0.45 or (inter / max(1, min_c)) >= 0.60:
                self._last_verified_fid = fid1
                if has_subtitle_border_motion(
                    f0, f1, core0, core1, self.y0, self.y1, self.x0, self.x1, self.out_h
                ):
                    use0, use1 = True, True
                else:
                    use0, use1 = False, False
                    static_skip = True
            else:
                use0 = fid0 == self._last_verified_fid
                use1 = self.passes_strict_sub(fid1, f1)
                self._last_verified_fid = fid1 if use1 else -1
        elif core0 is not None:
            use0 = (fid0 == self._last_verified_fid) or self.passes_strict_sub(fid0, f0)
            use1 = False
            self._last_verified_fid = -1
        elif core1 is not None:
            use0 = False
            use1 = self.passes_strict_sub(fid1, f1)
            self._last_verified_fid = fid1 if use1 else -1
        else:
            use0, use1 = False, False
            self._last_verified_fid = -1

        self._last_pair_key = pair_key
        self._last_pair_res = (use0, use1)
        self.last_pair_static_skip = static_skip
        return use0, use1

    def get_prepared_sub(self, fid: int, frame: np.ndarray, use_sub: bool) -> PreparedSubResult:
        if not use_sub:
            return frame, self.zero_gpu_mask, None
        key = (fid, 1)
        cached = self._prep_cache.get(key)
        if cached is not None:
            self._prep_cache.move_to_end(key)
            return cached
        core_h, dark_h, _ = self.get_raw_sub(fid, frame)
        if core_h is None or dark_h is None:
            return frame, self.zero_gpu_mask, None
        res = prepare_clean_subtitle_frame(
            frame, core_h, dark_h, self.y0, self.y1, self.x0, self.x1, self.out_h, self.out_w
        )
        self._prep_cache[key] = res
        if len(self._prep_cache) > SUB_PREP_CACHE_MAX:
            self._prep_cache.popitem(last=False)
        return res
