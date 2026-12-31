"""Neural PP-OCRv5 hardsub engine: async OpenVINO ROI detection, 5-frame temporal tracking,
clean-plate inpainting, and universal color-agnostic alpha-matte compositing."""

from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import sys
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .config import (
    CACHE_DIR,
    SUB_PREP_CACHE_MAX,
    SUB_RAW_CACHE_MAX,
    TEXT_DET_DEVICE,
    TEXT_DET_MODEL_PATH,
)

_PIL_BILINEAR = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
_VOID3 = np.dtype((np.void, 3))
_DET_H, _DET_W = 192, 960
_DIFF_SKIP_THRESH = 1.5
_OBS_MAX = max(12, SUB_RAW_CACHE_MAX)


@dataclass(frozen=True)
class DetBox:
    """Detected text line box in ROI coordinates (unclipped box + DBNet shrunk kernel)."""

    y0: int
    y1: int
    x0: int
    x1: int
    ky0: int
    ky1: int
    kx0: int
    kx1: int
    peak: float
    carried: bool = False


@dataclass
class PreparedSub:
    """Per-frame universal alpha matte and foreground ink buffer inside tight crop."""

    fy0: int
    fy1: int
    fx0: int
    fx1: int
    alpha_u8: np.ndarray
    fg_u8: np.ndarray
    obs_b: np.ndarray
    core_mask: np.ndarray
    version: int = 1


PreparedSubResult = Tuple[np.ndarray, np.ndarray, Optional[PreparedSub]]
_DetResult = Tuple[Optional[np.ndarray], List[DetBox]]


def detect_letterbox_bar_h(frame_u8: np.ndarray) -> int:
    """Detect symmetric top+bottom black letterbox bars in pixels (even-aligned), or 0."""
    out_h = frame_u8.shape[1]
    max_bar = int(out_h * 0.18)
    if max_bar < 16:
        return 0
    top_non = np.flatnonzero((frame_u8[0, :max_bar, ::8, :].max(axis=2) < 18).mean(axis=1) < 0.96)
    bot_non = np.flatnonzero((frame_u8[0, out_h - max_bar :, ::8, :].max(axis=2) < 18).mean(axis=1)[::-1] < 0.96)
    top_h = int(top_non[0]) if top_non.size else max_bar
    bot_h = int(bot_non[0]) if bot_non.size else max_bar
    bar_h = min(top_h, bot_h)
    if bar_h < 16 or abs(top_h - bot_h) > max(4, bar_h // 8):
        return 0
    mid = frame_u8[0, bar_h : out_h - bar_h : 8, ::16, :]
    return (bar_h & ~1) if (mid.size > 0 and int(mid.max()) > 35) else 0


def compute_subtitle_roi(
    out_h: int, out_w: int, tile_h: int, bar_h: int = 0
) -> Tuple[int, int, int, int, int]:
    """Compute subtitle tile split row and even-aligned bottom 30% ROI (y0, y1, x0, x1)."""
    sub_row_start = min(tile_h - 1, max(1, int(round((out_h * 0.82) / 64.0))))
    base_y0 = int(out_h * 0.70) & ~1
    y0 = min(base_y0, max(bar_h, int(bar_h + (out_h - 2 * bar_h) * 0.70)) & ~1) if (bar_h > 0 and out_h - 2 * bar_h >= 64) else base_y0
    return sub_row_start, y0, min(out_h, int(round(out_h * 0.99)) & ~1), int(out_w * 0.03) & ~1, min(out_w, int(round(out_w * 0.97)) & ~1)


def _dilate_box(m: np.ndarray, r: int) -> np.ndarray:
    """Separable binary box dilation by radius r in O(log r) passes."""
    out = m.copy()
    if r <= 0:
        return out
    for axis, limit in ((1, out.shape[1]), (0, out.shape[0])):
        step, rem = 1, r
        while rem > 0 and limit > 1:
            d = min(step, rem)
            if d < limit:
                tmp = out.copy()
                if axis == 1:
                    tmp[:, d:] |= out[:, :-d]
                    tmp[:, :-d] |= out[:, d:]
                else:
                    tmp[d:, :] |= out[:-d, :]
                    tmp[:-d, :] |= out[d:, :]
                out = tmp
            rem -= d
            step *= 2
    return out


def _luma_f32(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[:, :, 0].astype(np.float32) + 0.587 * rgb[:, :, 1].astype(np.float32) + 0.114 * rgb[:, :, 2].astype(np.float32)


def _max_abs_diff_u8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d0 = np.abs(a[:, :, 0].astype(np.int16) - b[:, :, 0].astype(np.int16))
    d1 = np.abs(a[:, :, 1].astype(np.int16) - b[:, :, 1].astype(np.int16))
    d2 = np.abs(a[:, :, 2].astype(np.int16) - b[:, :, 2].astype(np.int16))
    return np.maximum(np.maximum(d0, d1), d2).astype(np.uint8)


def _box_iou(a: DetBox, b: DetBox) -> Tuple[float, float]:
    iy0, iy1 = max(a.y0, b.y0), min(a.y1, b.y1)
    ix0, ix1 = max(a.x0, b.x0), min(a.x1, b.x1)
    if iy1 <= iy0 or ix1 <= ix0:
        return 0.0, 0.0
    inter = float((iy1 - iy0) * (ix1 - ix0))
    aa = float(max(1, (a.y1 - a.y0) * (a.x1 - a.x0)))
    ab = float(max(1, (b.y1 - b.y0) * (b.x1 - b.x0)))
    return inter / max(1.0, aa + ab - inter), inter / min(aa, ab)


def _merge_boxes(boxes: List[DetBox], carried: bool = False) -> DetBox:
    return DetBox(
        min(b.y0 for b in boxes), max(b.y1 for b in boxes), min(b.x0 for b in boxes), max(b.x1 for b in boxes),
        min(b.ky0 for b in boxes), max(b.ky1 for b in boxes), min(b.kx0 for b in boxes), max(b.kx1 for b in boxes),
        max(b.peak for b in boxes),
        carried=carried,
    )


def _box_pixel_match(f0: np.ndarray, f1: np.ndarray, box: DetBox, roi_y0: int, roi_x0: int) -> Tuple[float, float, float, float, float]:
    """Return (ncc, grad_ncc, static_frac, median_luma_diff, abs_mean_shift) inside box kernel."""
    ky0, ky1 = roi_y0 + box.ky0, roi_y0 + box.ky1
    kx0, kx1 = roi_x0 + box.kx0, roi_x0 + box.kx1
    step = 2 if (kx1 - kx0) >= 80 else 1
    p0, p1 = f0[0, ky0:ky1:step, kx0:kx1:step, :], f1[0, ky0:ky1:step, kx0:kx1:step, :]
    if p0.size == 0 or p1.shape != p0.shape:
        return 0.0, 0.0, 0.0, 255.0, 0.0
    y0, y1 = _luma_f32(p0), _luma_f32(p1)
    y0m, y1m = y0 - float(y0.mean()), y1 - float(y1.mean())
    denom = math.sqrt(float((y0m * y0m).sum() * (y1m * y1m).sum()))
    ncc = float((y0m * y1m).sum()) / denom if denom > 1e-2 else 0.0
    gncc = 0.0
    if y0.shape[1] >= 3:
        g0, g1 = y0[:, 1:] - y0[:, :-1], y1[:, 1:] - y1[:, :-1]
        gden = math.sqrt(float((g0 * g0).sum() * (g1 * g1).sum()))
        if gden > 1e-2:
            gncc = float((g0 * g1).sum()) / gden
    dy = y1 - y0
    return ncc, gncc, float((_max_abs_diff_u8(p0, p1) <= 18).mean()), float(np.median(np.abs(dy))), abs(float(dy.mean()))


def _is_same_text_content(ncc: float, gncc: float) -> bool:
    """True when luma+stroke-gradient correlation confirms identical text content."""
    return (ncc >= 0.58 and gncc >= 0.38) or (gncc >= 0.62)


def _extract_det_boxes(prob: np.ndarray, roi_u8: np.ndarray, roi_h: int, roi_w: int, out_h: int) -> List[DetBox]:
    """Extract horizontal text boxes from DBNet prob [192, 960] with asymmetric unclip."""
    mask = prob >= 0.30
    if not mask.any():
        return []
    sy_scale, sx_scale, s = float(roi_h) / float(prob.shape[0]), float(roi_w) / float(prob.shape[1]), out_h / 720.0
    min_w = max(36, int(round(0.04 * roi_w)))
    roi_rgb = roi_u8[0]
    ys = np.flatnonzero(mask.any(axis=1))
    boxes: List[DetBox] = []
    for ygrp in np.split(ys, np.flatnonzero(np.diff(ys) > 2) + 1):
        dy0, dy1 = int(ygrp[0]), int(ygrp[-1]) + 1
        band = mask[dy0:dy1, :]
        xs = np.flatnonzero(band.any(axis=0))
        if not xs.size:
            continue
        gap_x = max(14, int(round(2.6 * (dy1 - dy0))))
        for xgrp in np.split(xs, np.flatnonzero(np.diff(xs) > gap_x) + 1):
            dx0, dx1 = int(xgrp[0]), int(xgrp[-1]) + 1
            sub_y = np.flatnonzero(band[:, dx0:dx1].any(axis=1))
            if not sub_y.size:
                continue
            ky0_d, ky1_d = dy0 + int(sub_y[0]), dy0 + int(sub_y[-1]) + 1
            peak = float(prob[ky0_d:ky1_d, dx0:dx1].max())
            if peak < 0.60:
                continue
            ky0, ky1 = max(0, int(math.floor(ky0_d * sy_scale))), min(roi_h, int(math.ceil(ky1_d * sy_scale)))
            kx0, kx1 = max(0, int(math.floor(dx0 * sx_scale))), min(roi_w, int(math.ceil(dx1 * sx_scale)))
            bh, bw = max(1, ky1 - ky0), max(1, kx1 - kx0)
            kh_rel = bh / float(out_h)
            if bw < min_w or (bw / float(bh)) < 2.0 or kh_rel > 0.085:
                continue
            patch = roi_rgb[ky0:ky1, kx0:kx1, :].astype(np.int16)
            if patch.shape[0] < 2 or patch.shape[1] < 4:
                continue
            gx_hi = np.abs(patch[:, 1:, :] - patch[:, :-1, :]).max(axis=2) >= 18
            gx_frac = float(gx_hi.mean())
            if gx_frac < 0.045 or float(gx_hi.sum(axis=1).mean()) < 4.0 or (kh_rel > 0.058 and gx_frac < 0.14):
                continue
            nom_h = int(round(20.0 * s))
            excess = max(0, bh - nom_h)
            pt = max(max(4, int(round(0.35 * bh))), min(max(int(round(0.68 * bh)), int(round(13.5 * s))), int(round(15.0 * s)) - int(round(0.65 * excess))))
            pb = max(max(4, int(round(0.35 * bh))), min(max(int(round(0.62 * bh)), int(round(14.0 * s))), int(round(16.0 * s)) - int(round(0.40 * excess))))
            px = max(6, min(int(round(0.90 * bh)), int(round(30.0 * s))))
            boxes.append(DetBox(max(0, ky0 - pt), min(roi_h, ky1 + pb), max(0, kx0 - px), min(roi_w, kx1 + px), ky0, ky1, kx0, kx1, peak))

    # Preserve clean background strip between stacked 2-line subtitle boxes
    if len(boxes) >= 2:
        boxes.sort(key=lambda b: b.ky0)
        for i in range(len(boxes) - 1):
            a, b = boxes[i], boxes[i + 1]
            if a.ky1 < b.ky0 and min(a.x1, b.x1) > max(a.x0, b.x0) and a.y1 >= b.y0 - 2:
                ym = (a.ky1 + b.ky0) // 2
                boxes[i] = DetBox(a.y0, min(a.y1, ym - 1), a.x0, a.x1, a.ky0, a.ky1, a.kx0, a.kx1, a.peak)
                boxes[i + 1] = DetBox(max(b.y0, ym + 1), b.y1, b.x0, b.x1, b.ky0, b.ky1, b.kx0, b.kx1, b.peak)
    return boxes


class _OpenVINOTextDetector:
    """Fused OpenVINO PP-OCRv5_mobile_det ROI detector (uint8 NHWC -> BGR -> norm -> DBNet)."""

    def __init__(self, model_path: str, device: str) -> None:
        self.model_path, self.device = model_path, device
        self._core = self._req = None
        self._shape: Tuple[int, int] = (0, 0)
        self._disabled = False

    def _ensure_compiled(self, roi_h: int, roi_w: int) -> bool:
        if self._disabled:
            return False
        if self._req is not None and self._shape == (roi_h, roi_w):
            return True
        if not os.path.isfile(self.model_path):
            sys.stderr.write(f"Neural text detector not found at {self.model_path}; hardsub guard disabled.\n")
            self._disabled = True
            return False
        try:
            import openvino as ov
            from openvino import opset13 as ops

            if self._core is None:
                os.makedirs(CACHE_DIR, exist_ok=True)
                self._core = ov.Core()
                self._core.set_property({"CACHE_DIR": CACHE_DIR})
            base = self._core.read_model(self.model_path)
            base.reshape({base.inputs[0]: [1, 3, _DET_H, _DET_W]})

            roi_u8 = ops.parameter([1, roi_h, roi_w, 3], np.uint8, name="roi_u8")
            x = ops.transpose(ops.convert(roi_u8, "f32"), ops.constant(np.array([0, 3, 1, 2], dtype=np.int64)))
            # PP-OCRv5_mobile_det expects BGR channel order
            x = ops.gather(x, ops.constant(np.array([2, 1, 0], dtype=np.int64)), ops.constant(np.array(1, dtype=np.int64)))
            if roi_h != _DET_H or roi_w != _DET_W:
                x = ops.interpolate(
                    x, ops.constant(np.array([_DET_H, _DET_W], dtype=np.int64)),
                    mode="linear", shape_calculation_mode="sizes",
                    axes=ops.constant(np.array([2, 3], dtype=np.int64)),
                    coordinate_transformation_mode="half_pixel",
                )
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
            x_norm = ops.add(ops.multiply(x, ops.constant((1.0 / (255.0 * std)).astype(np.float32))), ops.constant((-mean / std).astype(np.float32)))
            for target in list(base.inputs[0].get_node().output(0).get_target_inputs()):
                target.replace_source_output(x_norm.output(0))

            model = ov.Model([base.outputs[0].get_node().input_value(0)], [roi_u8], f"ppocrv5_det_bgr_{roi_w}x{roi_h}_to_{_DET_W}x{_DET_H}")
            model.validate_nodes_and_infer_types()
            props: Dict[str, object] = {"PERFORMANCE_HINT": "LATENCY"}
            if self.device.upper().startswith("CPU"):
                props["INFERENCE_NUM_THREADS"] = 4
            elif self.device.upper().startswith("GPU"):
                props["INFERENCE_PRECISION_HINT"] = "f16"
            self._req = self._core.compile_model(model, self.device, props).create_infer_request()
            self._shape = (roi_h, roi_w)
            return True
        except Exception as exc:
            sys.stderr.write(f"Neural text detector disabled ({exc})\n")
            self._disabled = True
            return False

    def infer(self, roi_u8: np.ndarray) -> Optional[np.ndarray]:
        if not self._ensure_compiled(roi_u8.shape[1], roi_u8.shape[2]):
            return None
        try:
            self._req.infer({0: roi_u8})
            return np.array(self._req.get_output_tensor(0).data[0, 0], dtype=np.float32, copy=True)
        except Exception as exc:
            sys.stderr.write(f"Neural text detector runtime error; hardsub guard disabled ({exc})\n")
            self._disabled = True
            self._req = None
            return None


def _inpaint_half_res(fp: np.ndarray, mask_f: np.ndarray) -> np.ndarray:
    """Fast half-res 4-directional inverse-distance-squared IDW + 4-pass Jacobi diffusion."""
    bh, bw = mask_f.shape
    h_h, w_h = bh >> 1, bw >> 1
    valid_h = ~(mask_f[0::2, 0::2] | mask_f[1::2, 0::2] | mask_f[0::2, 1::2] | mask_f[1::2, 1::2])
    if not valid_h.any():
        valid_h[0, :] = valid_h[-1, :] = valid_h[:, 0] = valid_h[:, -1] = True

    p_f = ((fp[0::2, 0::2, :].astype(np.uint16) + fp[1::2, 0::2, :] + fp[0::2, 1::2, :] + fp[1::2, 1::2, :] + 2) >> 2).astype(np.float32)
    rec = p_f.copy()
    fy_all, fx_all = np.nonzero(~valid_h)
    if fy_all.size:
        rows, cols = np.arange(h_h, dtype=np.int32)[:, None], np.arange(w_h, dtype=np.int32)[None, :]
        idx_u = np.maximum.accumulate(np.where(valid_h, rows, -1), axis=0)[fy_all, fx_all]
        idx_d = np.minimum.accumulate(np.where(valid_h, rows, h_h)[::-1], axis=0)[::-1][fy_all, fx_all]
        idx_l = np.maximum.accumulate(np.where(valid_h, cols, -1), axis=1)[fy_all, fx_all]
        idx_r = np.minimum.accumulate(np.where(valid_h, cols, w_h)[:, ::-1], axis=1)[:, ::-1][fy_all, fx_all]
        hu, hd, hl, hr = idx_u >= 0, idx_d < h_h, idx_l >= 0, idx_r < w_h
        wu = np.where(hu, 1.0 / np.maximum(fy_all - idx_u, 1).astype(np.float32) ** 2, 0.0)
        wd = np.where(hd, 1.0 / np.maximum(idx_d - fy_all, 1).astype(np.float32) ** 2, 0.0)
        wl = np.where(hl, 1.0 / np.maximum(fx_all - idx_l, 1).astype(np.float32) ** 2, 0.0)
        wr = np.where(hr, 1.0 / np.maximum(idx_r - fx_all, 1).astype(np.float32) ** 2, 0.0)
        wsum = wu + wd + wl + wr
        ok = wsum > 0.0
        inv_w = np.where(ok, 1.0 / np.where(ok, wsum, 1.0), 0.0)
        blended = (
            p_f[np.where(hu, idx_u, 0), fx_all] * (wu * inv_w)[:, None]
            + p_f[np.where(hd, idx_d, h_h - 1), fx_all] * (wd * inv_w)[:, None]
            + p_f[fy_all, np.where(hl, idx_l, 0)] * (wl * inv_w)[:, None]
            + p_f[fy_all, np.where(hr, idx_r, w_h - 1)] * (wr * inv_w)[:, None]
        )
        rec[fy_all, fx_all] = np.where(ok[:, None], blended, p_f[fy_all, fx_all])
        if h_h >= 3 and w_h >= 3:
            inner = (fy_all > 0) & (fy_all < h_h - 1) & (fx_all > 0) & (fx_all < w_h - 1)
            if inner.any():
                rec_flat = rec.reshape(h_h * w_h, 3)
                idx_flat = (fy_all[inner] * w_h + fx_all[inner]).astype(np.intp)
                for _ in range(4):
                    rec_flat[idx_flat] = 0.25 * (
                        rec_flat[idx_flat - w_h] + rec_flat[idx_flat + w_h] + rec_flat[idx_flat - 1] + rec_flat[idx_flat + 1]
                    )
    return np.ascontiguousarray(Image.fromarray(np.clip(rec + 0.5, 0, 255).astype(np.uint8)).resize((bw, bh), _PIL_BILINEAR))


def prepare_clean_subtitle_frame(
    frame_u8: np.ndarray,
    boxes: List[DetBox],
    prob_192: Optional[np.ndarray],
    roi_y0: int,
    roi_y1: int,
    roi_x0: int,
    roi_x1: int,
    out_h: int,
    out_w: int,
    peer_frames: Optional[List[np.ndarray]] = None,
    is_fade: bool = False,
    version: int = 1,
) -> PreparedSubResult:
    """Build tight clean-flow inpainted frame, half-res GPU Formula B mask, and Porter-Duff AA matte."""
    if not boxes:
        return frame_u8, np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None
    s = out_h / 720.0
    pad = max(8, int(round(10.0 * s)))
    fy0 = max(0, (roi_y0 + min(b.y0 for b in boxes) - pad) & ~1)
    fy1 = min(out_h, (roi_y0 + max(b.y1 for b in boxes) + pad + 1) & ~1)
    fx0 = max(0, (roi_x0 + min(b.x0 for b in boxes) - pad) & ~1)
    fx1 = min(out_w, (roi_x0 + max(b.x1 for b in boxes) + pad + 1) & ~1)
    bh, bw = fy1 - fy0, fx1 - fx0
    if bh < 4 or bw < 4:
        return frame_u8, np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

    fp = frame_u8[0, fy0:fy1, fx0:fx1, :]
    fp_f = fp.astype(np.float32)
    m_box = np.zeros((bh, bw), dtype=bool)
    m_kern = np.zeros((bh, bw), dtype=bool)
    for b in boxes:
        bx0, bx1 = max(0, roi_x0 + b.x0 - fx0), min(bw, roi_x0 + b.x1 - fx0)
        by0, by1 = max(0, roi_y0 + b.y0 - fy0), min(bh, roi_y0 + b.y1 - fy0)
        bky0, bky1 = max(0, roi_y0 + b.ky0 - fy0), min(bh, roi_y0 + b.ky1 - fy0)
        m_box[by0:by1, bx0:bx1] = True
        m_kern[bky0:bky1, max(0, roi_x0 + b.kx0 - fx0) : min(bw, roi_x0 + b.kx1 - fx0)] = True

    prob_crop = np.zeros((bh, bw), dtype=np.float32)
    if prob_192 is not None:
        roi_h, roi_w = roi_y1 - roi_y0, roi_x1 - roi_x0
        cy0, cy1 = max(roi_y0, fy0) - roi_y0, min(roi_y1, fy1) - roi_y0
        cx0, cx1 = max(roi_x0, fx0) - roi_x0, min(roi_x1, fx1) - roi_x0
        if cy1 > cy0 and cx1 > cx0:
            p_im = Image.fromarray(prob_192, mode="F").resize(
                (cx1 - cx0, cy1 - cy0), _PIL_BILINEAR,
                box=(max(0.0, cx0 * (_DET_W / float(roi_w))), max(0.0, cy0 * (_DET_H / float(roi_h))),
                     min(float(_DET_W), cx1 * (_DET_W / float(roi_w))), min(float(_DET_H), cy1 * (_DET_H / float(roi_h)))),
            )
            prob_crop[(roi_y0 + cy0) - fy0 : (roi_y0 + cy1) - fy0, (roi_x0 + cx0) - fx0 : (roi_x0 + cx1) - fx0] = np.asarray(p_im, dtype=np.float32)

    is_static_any = np.ones((bh, bw), dtype=bool)
    if peer_frames and not is_fade:
        dt_min = np.full((bh, bw), 255, dtype=np.uint8)
        for pf in peer_frames:
            np.minimum(dt_min, _max_abs_diff_u8(fp, pf[0, fy0:fy1, fx0:fx1, :]), out=dt_min)
        is_static_any = dt_min <= 18

    # 1. Estimate exact glyph fill RGB from high-confidence static DBNet ridge
    ridge_hi = m_box & (prob_crop >= 0.40) & is_static_any
    if int(ridge_hi.sum()) < 16:
        ridge_hi = m_kern & is_static_any
    if int(ridge_hi.sum()) < 16:
        ridge_hi = m_kern
    fp_hi = fp_f[ridge_hi]
    y_hi = 0.299 * fp_hi[:, 0] + 0.587 * fp_hi[:, 1] + 0.114 * fp_hi[:, 2]
    ink_px = fp_hi[y_hi >= float(np.percentile(y_hi, 82))]
    f_fill = np.median(ink_px, axis=0).astype(np.float32) if ink_px.size else np.array([255.0, 255.0, 255.0], dtype=np.float32)
    y_fill = float(0.299 * f_fill[0] + 0.587 * f_fill[1] + 0.114 * f_fill[2])

    # 2. Extract thin glyph fill strokes (rejecting solid bright background blobs
    #    and floating bright highlights above the text line while keeping all accents/dots)
    tol_fill = 44.0 if (not is_fade or y_fill >= 120.0) else max(18.0, min(44.0, 0.35 * y_fill))
    ink_dist = np.abs(fp_f - f_fill[None, None, :]).max(axis=2)
    cand_fill = m_box & is_static_any & (ink_dist <= tol_fill)
    r_blob = max(4, int(round(4.5 * s)))
    big_blob = _dilate_box(~_dilate_box(~cand_fill, r_blob), r_blob + 2)
    m_fill = (cand_fill & (~big_blob)) | (m_box & is_static_any & (prob_crop >= 0.40) & (ink_dist <= 28.0))
    # Font-size-adaptive x-height anchor per box: keeps all stems, descenders, and diacritics
    # while rejecting floating highlights (e.g. eye-shine) above the accent band.
    m_body_fill = np.zeros((bh, bw), dtype=bool)
    r_acc = max(4, int(round(6.0 * s)))
    for b in boxes:
        bx0, bx1 = max(0, roi_x0 + b.x0 - fx0), min(bw, roi_x0 + b.x1 - fx0)
        by0, by1 = max(0, roi_y0 + b.y0 - fy0), min(bh, roi_y0 + b.y1 - fy0)
        bky0, bky1 = max(0, roi_y0 + b.ky0 - fy0), min(bh, roi_y0 + b.ky1 - fy0)
        if by1 <= by0 or bx1 <= bx0:
            continue
        row_cnt = m_fill[by0:by1, bx0:bx1].sum(axis=1)
        rmax = int(row_cnt.max()) if row_cnt.size else 0
        dense = np.flatnonzero(row_cnt >= max(4, int(0.25 * rmax)))
        if dense.size >= 2:
            y_bt = by0 + int(dense[0])
            y_bb = by0 + int(dense[-1]) + 1
            h_body = max(8, y_bb - y_bt)
            r_acc = max(r_acc, int(round(0.38 * h_body)))
            m_body_fill[y_bt:by1, bx0:bx1] |= m_fill[y_bt:by1, bx0:bx1]
        else:
            m_body_fill[bky0:by1, bx0:bx1] |= m_fill[bky0:by1, bx0:bx1]
    if m_body_fill.any():
        m_stem = m_body_fill.copy()
        max_grow = max(6, int(round(12.0 * s)))
        for _ in range(max_grow):
            nxt = _dilate_box(m_stem, 1) & m_fill
            if not (nxt & (~m_stem)).any():
                break
            m_stem |= nxt
        r_acc_x = max(3, int(round(5.0 * s)))
        up_base = m_body_fill.copy()
        for dx in range(1, r_acc_x + 1):
            if dx < bw:
                up_base[:, dx:] |= m_body_fill[:, :-dx]
                up_base[:, :-dx] |= m_body_fill[:, dx:]
        up_reach = up_base.copy()
        for d in range(1, r_acc + 1):
            if d < bh:
                up_reach[:-d, :] |= up_base[d:, :]
        acc_cur = m_stem | (m_fill & up_reach)
        for _ in range(max(4, int(round(6.0 * s)))):
            nxt = _dilate_box(acc_cur, 1) & m_fill
            if not (nxt & (~acc_cur)).any():
                break
            acc_cur |= nxt
        m_fill = acc_cur

    # 3. Measure true outline RGB in tight outer ring and grow strictly hugging outline
    r_in = max(1, int(round(1.3 * s)))
    r_out_sample = max(2, int(round(3.0 * s)))
    ring_out = _dilate_box(m_fill, r_out_sample) & (~_dilate_box(m_fill, max(1, int(round(1.0 * s))))) & m_box
    r_px = fp_f[ring_out & is_static_any]
    if r_px.shape[0] < 24:
        r_px = fp_f[ring_out]
    has_outline = False
    f_out = np.zeros(3, dtype=np.float32)
    f_shadow = np.zeros(3, dtype=np.float32)
    m_outline = np.zeros((bh, bw), dtype=bool)
    if r_px.shape[0] >= 16:
        r_y = 0.299 * r_px[:, 0] + 0.587 * r_px[:, 1] + 0.114 * r_px[:, 2]
        dark_margin = min(45.0, max(20.0, 0.35 * y_fill))
        r_diff = np.abs(r_px - f_fill[None, :]).max(axis=1)
        cand_out = r_px[(r_y < y_fill - dark_margin) | (r_diff >= 65.0)]
        if cand_out.shape[0] >= 16:
            co_y = 0.299 * cand_out[:, 0] + 0.587 * cand_out[:, 1] + 0.114 * cand_out[:, 2]
            seed_px = cand_out[co_y <= float(np.percentile(co_y, 50))]
            f0_out = np.median(seed_px, axis=0).astype(np.float32)
            f_shadow = f0_out
            if cand_out.shape[0] >= int(0.30 * r_px.shape[0]):
                close = np.sum((cand_out - f0_out[None, :]) ** 2, axis=1) <= 36.0 ** 2
                if int(close.sum()) >= max(16, int(0.35 * r_px.shape[0])):
                    f_out = np.median(cand_out[close], axis=0).astype(np.float32)
                    has_outline = True

    if has_outline:
        d_out2 = np.sum((fp_f - f_out[None, None, :]) ** 2, axis=2)
        y_out = float(0.299 * f_out[0] + 0.587 * f_out[1] + 0.114 * f_out[2])
        r_out_eff = max(3, int(round(6.0 * s))) if y_out < 18.0 else max(2, int(round(3.5 * s)))

        d_fo = f_fill - f_out
        d_fo2 = float(np.dot(d_fo, d_fo))
        near_fill = _dilate_box(m_fill, r_out_eff) & (~m_fill) & m_box
        inner_ring = _dilate_box(m_fill, r_in) & (~m_fill) & m_box
        m_trans = np.zeros((bh, bw), dtype=bool)
        if d_fo2 > 25.0 ** 2 and inner_ring.any():
            iy, ix = np.nonzero(inner_ring & is_static_any)
            if iy.size:
                diff = fp_f[iy, ix] - f_out[None, :]
                t = (diff @ d_fo) / d_fo2
                tc = np.clip(t, 0.0, 1.0)
                perp = np.abs(diff - tc[:, None] * d_fo[None, :]).max(axis=1)
                ok_t = (t >= -0.05) & (t <= 1.05) & (perp <= 22.0)
                m_trans[iy[ok_t], ix[ok_t]] = True
        out_tol = 36.0 if y_out < 18.0 else 28.0
        out_cand = near_fill & is_static_any & (d_out2 <= out_tol ** 2)
        cur = m_fill | m_trans
        for _ in range(r_out_eff):
            nxt = _dilate_box(cur, 1) & out_cand
            if not (nxt & (~cur)).any():
                break
            cur |= nxt
        m_outline = cur & (~m_fill)

    m_core = m_fill | m_outline
    if not m_core.any():
        m_core = m_box & (prob_crop >= 0.30)
    if not m_core.any():
        return frame_u8, np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8), None

    # 4. Tight inpaint + exact Porter-Duff inverse AA matte on 100% of (m_inpaint \ m_core)
    m_box_pad = _dilate_box(m_box, 2)
    r_aa = max(1, int(round(1.5 * s)))
    m_inpaint = _dilate_box(m_core, r_aa) & m_box_pad
    b_tight = _inpaint_half_res(fp, m_inpaint)

    alpha_u8 = np.zeros((bh, bw), dtype=np.uint8)
    fg_u8 = fp.copy()
    obs_b = np.zeros((bh, bw), dtype=bool)
    alpha_u8[m_core] = 255

    hy, hx = np.nonzero(m_inpaint & (~m_core))
    if hy.size:
        ip_h = fp_f[hy, hx]
        bp_h = b_tight[hy, hx].astype(np.float32)
        if has_outline:
            f_edge_h = np.broadcast_to(f_out[None, :], ip_h.shape)
            v = f_edge_h - bp_h
            d2 = np.sum(v * v, axis=1)
            a_proj = np.clip(np.sum((ip_h - bp_h) * v, axis=1) / np.maximum(d2, 24.0 ** 2), 0.0, 1.0)
        else:
            v_f = f_fill[None, :] - bp_h
            d2_f = np.sum(v_f * v_f, axis=1)
            a_f = np.clip(np.sum((ip_h - bp_h) * v_f, axis=1) / np.maximum(d2_f, 24.0 ** 2), 0.0, 1.0)
            v_s = f_shadow[None, :] - bp_h
            d2_s = np.sum(v_s * v_s, axis=1)
            a_s = np.clip(np.sum((ip_h - bp_h) * v_s, axis=1) / np.maximum(d2_s, 24.0 ** 2), 0.0, 1.0)
            use_f = a_f >= a_s
            f_edge_h = np.where(use_f[:, None], f_fill[None, :], f_shadow[None, :])
            v = np.where(use_f[:, None], v_f, v_s)
            d2 = np.where(use_f, d2_f, d2_s)
            a_proj = np.where(use_f, a_f, a_s)
        # Luma-consistent confidence (immune to YUV 4:2:0 chroma subsampling on saturated edges)
        i_hat = bp_h + a_proj[:, None] * v
        y_err = np.abs(
            0.299 * (ip_h[:, 0] - i_hat[:, 0])
            + 0.587 * (ip_h[:, 1] - i_hat[:, 1])
            + 0.114 * (ip_h[:, 2] - i_hat[:, 2])
        )
        conf = np.clip((48.0 - y_err) / 24.0, 0.0, 1.0)
        a_h = a_proj * conf
        alpha_u8[hy, hx] = np.clip(a_h * 254.0 + 0.5, 0.0, 254.0).astype(np.uint8)
        fg_u8[hy, hx] = np.clip(f_edge_h + 0.5, 0.0, 255.0).astype(np.uint8)
        obs_b[hy, hx] = d2 >= 28.0 ** 2

    fc = frame_u8.copy()
    dst_sub = fc[0, fy0:fy1, fx0:fx1, :]
    if dst_sub.strides[2] == 1 and dst_sub.strides[1] == 3 and b_tight.flags.c_contiguous:
        np.copyto(dst_sub.view(_VOID3).squeeze(-1), b_tight.view(_VOID3).squeeze(-1), where=m_inpaint)
    else:
        np.copyto(dst_sub, b_tight, where=m_inpaint[:, :, None])

    m_inp_h = m_inpaint[0::2, 0::2] | m_inpaint[1::2, 0::2] | m_inpaint[0::2, 1::2] | m_inpaint[1::2, 1::2]
    gpu_m = np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8)
    gpu_m[0, 0, fy0 >> 1 : fy1 >> 1, fx0 >> 1 : fx1 >> 1] = m_inp_h.astype(np.uint8) * 255
    return fc, gpu_m, PreparedSub(fy0, fy1, fx0, fx1, alpha_u8, fg_u8, obs_b, m_core, version)


def composite_verified_sub_inplace(
    out_u8: np.ndarray,
    f0: np.ndarray,
    f1: np.ndarray,
    frac: float,
    prep0: Optional[PreparedSub],
    prep1: Optional[PreparedSub],
    same_sub: bool,
) -> bool:
    """Composite crisp core glyphs and observability-gated alpha-matte halo onto out_u8."""
    src_u8 = f0 if frac < 0.5 else f1
    p_self, p_oth = (prep0, prep1) if frac < 0.5 else (prep1, prep0)
    if p_self is None:
        return False

    fy0, fy1, fx0, fx1 = p_self.fy0, p_self.fy1, p_self.fx0, p_self.fx1
    dst, src = out_u8[0, fy0:fy1, fx0:fx1, :], src_u8[0, fy0:fy1, fx0:fx1, :]
    src0, src1 = f0[0, fy0:fy1, fx0:fx1, :], f1[0, fy0:fy1, fx0:fx1, :]

    is_fade = False
    if same_sub and p_oth is not None and p_self.core_mask.any():
        c0, c1 = src0[p_self.core_mask].astype(np.float32), src1[p_self.core_mask].astype(np.float32)
        y0 = 0.299 * c0[:, 0] + 0.587 * c0[:, 1] + 0.114 * c0[:, 2]
        y1 = 0.299 * c1[:, 0] + 0.587 * c1[:, 1] + 0.114 * c1[:, 2]
        dy = y1 - y0
        if float(np.median(np.abs(dy))) >= 3.0 and abs(float(dy.mean())) >= 2.5:
            y0m, y1m = y0 - float(y0.mean()), y1 - float(y1.mean())
            den = math.sqrt(float((y0m * y0m).sum() * (y1m * y1m).sum()))
            is_fade = den > 1e-2 and (float((y0m * y1m).sum()) / den) >= 0.78

    if is_fade:
        ay, ax = np.nonzero(p_self.alpha_u8 > 2)
        if not ay.size:
            return False
        w1 = float(frac)
        fg_f = np.clip((1.0 - w1) * src0[ay, ax].astype(np.float32) + w1 * src1[ay, ax].astype(np.float32) + 0.5, 0.0, 255.0).astype(np.uint16)
        a16 = p_self.alpha_u8[ay, ax].astype(np.uint16)[:, None]
        dst[ay, ax] = (((255 - a16) * dst[ay, ax].astype(np.uint16) + a16 * fg_f + 128) // 255).astype(np.uint8)
        return True

    cy, cx = np.nonzero(p_self.core_mask)
    if cy.size:
        dst[cy, cx] = src[cy, cx]

    hy, hx = np.nonzero((p_self.alpha_u8 > 2) & (~p_self.core_mask))
    if hy.size:
        a_self = p_self.alpha_u8[hy, hx]
        if same_sub and p_oth is not None:
            o_self = p_self.obs_b[hy, hx]
            if (p_oth.fy0, p_oth.fy1, p_oth.fx0, p_oth.fx1) == (fy0, fy1, fx0, fx1):
                a_oth, o_oth = p_oth.alpha_u8[hy, hx], p_oth.obs_b[hy, hx]
            else:
                o_bh, o_bw = p_oth.alpha_u8.shape
                oy, ox = (fy0 - p_oth.fy0) + hy, (fx0 - p_oth.fx0) + hx
                in_b = (oy >= 0) & (oy < o_bh) & (ox >= 0) & (ox < o_bw)
                a_oth, o_oth = np.zeros(hy.shape[0], dtype=np.uint8), np.zeros(hy.shape[0], dtype=bool)
                if in_b.any():
                    a_oth[in_b], o_oth[in_b] = p_oth.alpha_u8[oy[in_b], ox[in_b]], p_oth.obs_b[oy[in_b], ox[in_b]]
            a_stab = np.where(o_self & o_oth, np.minimum(a_self, a_oth), np.where(o_self, a_self, np.where(o_oth, a_oth, np.maximum(a_self, a_oth))))
        else:
            a_stab = a_self
        keep = a_stab > 2
        if keep.any():
            ky, kx = hy[keep], hx[keep]
            a16 = a_stab[keep].astype(np.uint16)[:, None]
            dst[ky, kx] = (((255 - a16) * dst[ky, kx].astype(np.uint16) + a16 * p_self.fg_u8[ky, kx].astype(np.uint16) + 128) // 255).astype(np.uint8)
    return bool(cy.size or hy.size)


class SubtitleTracker:
    """Async CPU PP-OCRv5_mobile_det tracker with 5-frame temporal consensus,
    1-frame dropout bridge, anti-half-erase invariant, and cache-coherent clean plates."""

    def __init__(self, out_h: int, out_w: int, y0: int, y1: int, x0: int, x1: int) -> None:
        self.out_h, self.out_w, self.y0, self.y1, self.x0, self.x1 = out_h, out_w, y0, y1, x0, x1
        self.zero_gpu_mask = np.zeros((1, 1, out_h >> 1, out_w >> 1), dtype=np.uint8)
        self._detector: Optional[_OpenVINOTextDetector] = _OpenVINOTextDetector(TEXT_DET_MODEL_PATH, TEXT_DET_DEVICE)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rife-textdet")
        self._closed = False
        self._roi_epoch = 0
        self._prev_roi_epoch = -1
        self._prev_small: Optional[np.ndarray] = None
        self._prev_roi_shape: Tuple[int, int] = (0, 0)
        self._prev_det_res: _DetResult = (None, [])

        self._obs_order: Deque[int] = deque(maxlen=_OBS_MAX)
        self._obs_frames: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._det_futures: "OrderedDict[int, Future[_DetResult]]" = OrderedDict()
        self._raw_cache: "OrderedDict[int, _DetResult]" = OrderedDict()
        self._confirmed_boxes: "OrderedDict[int, List[DetBox]]" = OrderedDict()
        self._pair_meta: Dict[int, Tuple[List[int], bool]] = {}
        self._prep_cache: "OrderedDict[int, Tuple[PreparedSubResult, Tuple[Tuple[int, ...], ...]]]" = OrderedDict()
        self._prep_version = 0
        self._last_pair_key: Tuple[int, int] = (-1, -1)
        self._last_pair_res: Tuple[bool, bool, bool] = (False, False, False)
        self._lb_locked, self._lb_bar_h, self._lb_seen = False, 0, -1

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=True, cancel_futures=True)

    def _maybe_update_letterbox(self, frame: np.ndarray) -> None:
        if self._lb_locked or int(frame[0, ::16, ::16, :].max()) <= 35:
            return
        bh = detect_letterbox_bar_h(frame)
        if bh == self._lb_seen:
            self._lb_locked = True
            if bh > 0 and bh != self._lb_bar_h:
                self._lb_bar_h = bh
                _, ny0, ny1, nx0, nx1 = compute_subtitle_roi(self.out_h, self.out_w, (self.out_h + 63) // 64, bar_h=bh)
                if (ny0, ny1, nx0, nx1) != (self.y0, self.y1, self.x0, self.x1):
                    self.y0, self.y1, self.x0, self.x1 = ny0, ny1, nx0, nx1
                    self._roi_epoch += 1
                    self._prev_small = None
                    self._prev_roi_shape = (0, 0)
                    self._prev_det_res = (None, [])
                    self._last_pair_key = (-1, -1)
                    self._last_pair_res = (False, False, False)
                    for fut in self._det_futures.values():
                        fut.cancel()
                    for cache in (self._det_futures, self._raw_cache, self._confirmed_boxes, self._pair_meta, self._prep_cache):
                        cache.clear()
        else:
            self._lb_seen = bh

    def _run_det_worker(self, roi_u8: np.ndarray, roi_h: int, roi_w: int, roi_epoch: int) -> _DetResult:
        det = self._detector
        if det is None or det._disabled:
            return (None, [])
        small = roi_u8[0, ::4, ::4, :].astype(np.int16)
        if (
            self._prev_roi_epoch == roi_epoch
            and self._prev_small is not None
            and self._prev_roi_shape == (roi_h, roi_w)
            and float(np.abs(small - self._prev_small).mean()) < _DIFF_SKIP_THRESH
        ):
            return self._prev_det_res
        prob = det.infer(roi_u8)
        boxes = _extract_det_boxes(prob, roi_u8, roi_h, roi_w, self.out_h) if prob is not None else []
        self._prev_roi_epoch = roi_epoch
        self._prev_small, self._prev_roi_shape, self._prev_det_res = small, (roi_h, roi_w), (prob, boxes)
        return self._prev_det_res

    def _submit_det(self, fid: int, frame: np.ndarray) -> Optional[Future[_DetResult]]:
        if self._closed or self._detector is None or self._detector._disabled:
            return None
        roi_u8 = np.ascontiguousarray(frame[:, self.y0 : self.y1, self.x0 : self.x1, :])
        fut = self._executor.submit(
            self._run_det_worker, roi_u8, self.y1 - self.y0, self.x1 - self.x0, self._roi_epoch
        )
        self._det_futures[fid] = fut
        return fut

    def observe(self, fid: int, frame: np.ndarray) -> None:
        """Submit frame ROI to the async CPU detector for 5-frame lookahead."""
        if self._closed or fid < 0:
            return
        if fid in self._obs_frames:
            if fid not in self._det_futures and fid not in self._raw_cache:
                self._submit_det(fid, frame)
            return
        self._maybe_update_letterbox(frame)
        self._obs_order.append(fid)
        self._obs_frames[fid] = frame
        if len(self._obs_frames) > _OBS_MAX:
            old_fid, _ = self._obs_frames.popitem(last=False)
            for d in (self._det_futures, self._raw_cache, self._confirmed_boxes, self._pair_meta):
                d.pop(old_fid, None)
        self._submit_det(fid, frame)

    def _get_raw(self, fid: int, frame: Optional[np.ndarray] = None) -> _DetResult:
        cached = self._raw_cache.get(fid)
        if cached is not None:
            self._raw_cache.move_to_end(fid)
            return cached
        fut = self._det_futures.get(fid)
        if fut is None:
            if frame is None:
                frame = self._obs_frames.get(fid)
            if frame is None:
                return (None, [])
            self.observe(fid, frame)
            fut = self._det_futures.get(fid)
            if fut is None:
                return (None, [])
        try:
            res = fut.result()
        except Exception as exc:
            sys.stderr.write(f"Subtitle detector worker failed; hardsub guard disabled ({exc})\n")
            if self._detector is not None:
                self._detector._disabled = True
            self._detector = None
            for pending in self._det_futures.values():
                pending.cancel()
            self._det_futures.clear()
            res = (None, [])
        self._raw_cache[fid] = res
        if len(self._raw_cache) > _OBS_MAX:
            self._raw_cache.popitem(last=False)
        return res

    def _neighbor_fids(self, fid: int) -> Tuple[List[int], List[int]]:
        order = list(self._obs_order)
        if fid not in order:
            return [], []
        idx = order.index(fid)
        return [order[j] for j in (idx - 1, idx - 2) if j >= 0], [order[j] for j in (idx + 1, idx + 2) if j < len(order)]

    def _resolve_consensus(self, fid: int, frame: np.ndarray) -> List[DetBox]:
        """5-frame temporal consensus: persistence filter + 1-frame dropout bridge."""
        if fid in self._confirmed_boxes:
            return self._confirmed_boxes[fid]
        _, raw_boxes = self._get_raw(fid, frame)
        prevs, nexts = self._neighbor_fids(fid)
        neighbors = prevs + nexts
        confirmed: List[DetBox] = []
        if not neighbors:
            confirmed = [b for b in raw_boxes if b.peak >= 0.75]
        else:
            for b in raw_boxes:
                group = [b]
                for nfid in neighbors:
                    nf = self._obs_frames.get(nfid)
                    if nf is None:
                        continue
                    for nb in self._get_raw(nfid, nf)[1]:
                        iou, ov = _box_iou(b, nb)
                        if iou >= 0.50 or ov >= 0.65:
                            ncc, gncc, _, _, _ = _box_pixel_match(frame, nf, b, self.y0, self.x0)
                            if _is_same_text_content(ncc, gncc):
                                group.append(nb)
                                break
                if len(group) >= 2:
                    confirmed.append(_merge_boxes(group, carried=False))
            if prevs and nexts:
                pf, nf = self._obs_frames.get(prevs[0]), self._obs_frames.get(nexts[0])
                if pf is not None and nf is not None:
                    for pb in self._get_raw(prevs[0], pf)[1]:
                        if any(_box_iou(pb, cb)[0] >= 0.40 for cb in confirmed):
                            continue
                        for nb in self._get_raw(nexts[0], nf)[1]:
                            iou, ov = _box_iou(pb, nb)
                            if iou >= 0.55 or ov >= 0.70:
                                ncc_p, gncc_p, _, _, _ = _box_pixel_match(frame, pf, pb, self.y0, self.x0)
                                ncc_n, gncc_n, _, _, _ = _box_pixel_match(frame, nf, nb, self.y0, self.x0)
                                if _is_same_text_content(ncc_p, gncc_p) or _is_same_text_content(ncc_n, gncc_n):
                                    confirmed.append(_merge_boxes([pb, nb], carried=True))
                                    break
        self._confirmed_boxes[fid] = confirmed
        if len(self._confirmed_boxes) > _OBS_MAX:
            self._confirmed_boxes.popitem(last=False)
        return confirmed

    def _carry_missing(self, src_boxes: List[DetBox], dst_boxes: List[DetBox], f0: np.ndarray, f1: np.ndarray) -> bool:
        """Carry raw-detected boxes across a 1-frame detector miss (strict max_carry=1)."""
        carried = False
        for b in list(src_boxes):
            if b.carried:
                continue
            if not any(_box_iou(b, db)[0] >= 0.40 or _box_iou(b, db)[1] >= 0.55 for db in dst_boxes):
                ncc, gncc, _, _, _ = _box_pixel_match(f0, f1, b, self.y0, self.x0)
                if _is_same_text_content(ncc, gncc):
                    dst_boxes.append(DetBox(b.y0, b.y1, b.x0, b.x1, b.ky0, b.ky1, b.kx0, b.kx1, b.peak, carried=True))
                    carried = True
        return carried

    def verify_subtitle_pair(self, fid0: int, f0: np.ndarray, fid1: int, f1: np.ndarray) -> Tuple[bool, bool, bool]:
        """Verify subtitle presence across (fid0, fid1) with content-verified anti-half-erase."""
        pair_key = (fid0, fid1)
        if pair_key == self._last_pair_key:
            return self._last_pair_res
        self.observe(fid0, f0)
        self.observe(fid1, f1)
        boxes0 = list(self._resolve_consensus(fid0, f0))
        boxes1 = list(self._resolve_consensus(fid1, f1))

        if self._carry_missing(boxes0, boxes1, f0, f1):
            self._confirmed_boxes[fid1] = boxes1
        if self._carry_missing(boxes1, boxes0, f0, f1):
            self._confirmed_boxes[fid0] = boxes0

        use0, use1 = len(boxes0) > 0, len(boxes1) > 0
        same_sub = is_fade = False
        if use0 and use1:
            matched = 0
            for b0 in boxes0:
                best_b1 = max(boxes1, key=lambda b1: max(_box_iou(b0, b1)[0], 0.85 * _box_iou(b0, b1)[1]))
                iou, ov = _box_iou(b0, best_b1)
                if max(iou, 0.85 * ov) >= 0.55:
                    ncc, gncc, _, med_d, shift = _box_pixel_match(f0, f1, b0, self.y0, self.x0)
                    if _is_same_text_content(ncc, gncc):
                        matched += 1
                        if ncc >= 0.80 and med_d >= 3.0 and shift >= 2.5:
                            is_fade = True
            same_sub = matched > 0 and matched >= min(len(boxes0), len(boxes1))

        if same_sub:
            for a, b in ((fid0, fid1), (fid1, fid0)):
                peers, f_flag = self._pair_meta.get(a, ([], False))
                self._pair_meta[a] = ((peers + [b])[-2:] if b not in peers else peers, f_flag or is_fade)

        self._last_pair_key, self._last_pair_res = pair_key, (use0, use1, same_sub)
        return use0, use1, same_sub

    def get_prepared_sub(self, fid: int, frame: np.ndarray, use_sub: bool) -> PreparedSubResult:
        """Return cache-coherent (clean_frame, gpu_mask, PreparedSub) for fid."""
        if not use_sub:
            return frame, self.zero_gpu_mask, None
        boxes = self._confirmed_boxes.get(fid)
        if not boxes:
            return frame, self.zero_gpu_mask, None

        sig = tuple((b.y0, b.y1, b.x0, b.x1) for b in boxes)
        cached = self._prep_cache.get(fid)
        if cached is not None and cached[1] == sig:
            self._prep_cache.move_to_end(fid)
            return cached[0]

        prob, _ = self._get_raw(fid, frame)
        peer_fids, is_fade = self._pair_meta.get(fid, ([], False))
        peers = [self._obs_frames[pf] for pf in peer_fids if pf in self._obs_frames]
        _, nexts = self._neighbor_fids(fid)
        if nexts and nexts[0] not in peer_fids:
            nf = self._obs_frames.get(nexts[0])
            if nf is not None:
                nboxes = self._resolve_consensus(nexts[0], nf)
                if nboxes and any(max(_box_iou(boxes[0], nb)[0], 0.85 * _box_iou(boxes[0], nb)[1]) >= 0.55 for nb in nboxes):
                    ncc, gncc, _, med_d, shift = _box_pixel_match(frame, nf, boxes[0], self.y0, self.x0)
                    if _is_same_text_content(ncc, gncc):
                        if ncc >= 0.80 and med_d >= 3.0 and shift >= 2.5:
                            is_fade = True
                        else:
                            peers.append(nf)

        self._prep_version += 1
        res = prepare_clean_subtitle_frame(
            frame, boxes, prob, self.y0, self.y1, self.x0, self.x1,
            self.out_h, self.out_w, peer_frames=peers, is_fade=is_fade, version=self._prep_version,
        )
        self._prep_cache[fid] = (res, sig)
        self._prep_cache.move_to_end(fid)
        if len(self._prep_cache) > SUB_PREP_CACHE_MAX:
            self._prep_cache.popitem(last=False)
        return res
