"""OpenVINO GPU graph builders for RIFE v4.25 split /encode, Formula B disocclusion, and tile telemetry."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def pick_flow_dims(out_h: int, out_w: int) -> Tuple[int, int]:
    """Exact 0.5x aspect-preserving flow resolution (540x960 for 1080p, 360x640 for 720p)."""
    if out_h <= 480:
        return out_h, out_w
    fh = max(360, round(out_h * 0.5) & ~1)
    fw = max(640, round(out_w * 0.5) & ~1)
    return fh, fw


def build_ov_compile_props(device: str, hint: str) -> Dict[str, str]:
    """Return OpenVINO compile properties for the target device and performance hint."""
    props: Dict[str, str] = {"PERFORMANCE_HINT": hint}
    if device.upper().startswith("GPU"):
        props["INFERENCE_PRECISION_HINT"] = "f16"
    return props


def _ov_resize_nchw(ops, x, th: int, tw: int, mode: str = "linear", coord: str = "half_pixel"):
    return ops.interpolate(
        x,
        ops.constant(np.array([th, tw], dtype=np.int64)),
        mode=mode,
        shape_calculation_mode="sizes",
        axes=ops.constant(np.array([2, 3], dtype=np.int64)),
        coordinate_transformation_mode=coord,
    )


def _build_warp_and_err_outputs(
    ops,
    i0,
    i1,
    flow_node,
    mask_node,
    out_h: int,
    out_w: int,
    flow_h: int,
    flow_w: int,
    with_err_tiles: bool = False,
    m0_u8=None,
    m1_u8=None,
):
    perm_nhwc = ops.constant(np.array([0, 2, 3, 1], dtype=np.int64))
    s0 = ops.constant(np.array([0, 0], dtype=np.int64))
    s1 = ops.constant(np.array([flow_h, flow_w], dtype=np.int64))
    st = ops.constant(np.array([1, 1], dtype=np.int64))
    ax = ops.constant(np.array([2, 3], dtype=np.int64))

    flow_crop = ops.slice(flow_node.output(0), s0, s1, st, ax)
    mask_crop = ops.slice(mask_node.output(0), s0, s1, st, ax)

    one = ops.constant(np.array(1.0, dtype=np.float32))
    norm_scale = ops.constant(
        np.array([[[[2.0 / (flow_w - 1.0)]], [[2.0 / (flow_h - 1.0)]]]], dtype=np.float32)
    )
    flow_lo_2 = ops.reshape(flow_crop, ops.constant(np.array([2, 2, flow_h, flow_w], dtype=np.int64)), False)
    flow_lo_norm = ops.multiply(flow_lo_2, norm_scale)

    clean_w_up = None
    if m0_u8 is not None and m1_u8 is not None:
        c_255 = ops.constant(np.array(1.0 / 255.0, dtype=np.float32))
        m_2_f = ops.multiply(ops.convert(ops.concat([m0_u8, m1_u8], axis=0), "f32"), c_255)
        mh, mw = out_h // 2, out_w // 2
        if flow_h == mh and flow_w == mw:
            flow_m_norm = flow_lo_norm
        else:
            flow_m_norm = _ov_resize_nchw(ops, flow_lo_norm, mh, mw, "linear", "align_corners")

        gx_m = np.linspace(-1.0, 1.0, mw, dtype=np.float32)
        gy_m = np.linspace(-1.0, 1.0, mh, dtype=np.float32)
        xx_m, yy_m = np.meshgrid(gx_m, gy_m)
        base_grid_m = np.stack([xx_m, yy_m], axis=0)[None, ...]
        grid_m_nhwc = ops.transpose(ops.add(ops.constant(base_grid_m), flow_m_norm), perm_nhwc)

        warped_m = ops.grid_sample(
            m_2_f,
            grid_m_nhwc,
            {"align_corners": True, "mode": "bilinear", "padding_mode": "border"},
        )
        wm0, wm1 = ops.split(warped_m, ops.constant(np.array(0, dtype=np.int64)), 2).outputs()

        # Branchless FP16-safe Formula B disocclusion un-ghosting:
        #   mask_eff = mask_src + (1 - mask_src)*wm1*(1 - wm0) - mask_src*wm0*(1 - wm1)
        if flow_h == mh and flow_w == mw:
            one_m_mask = ops.subtract(one, mask_crop)
            one_m_wm0 = ops.subtract(one, wm0)
            one_m_wm1 = ops.subtract(one, wm1)
            push_to_w0 = ops.multiply(ops.multiply(one_m_mask, wm1), one_m_wm0)
            push_to_w1 = ops.multiply(ops.multiply(mask_crop, wm0), one_m_wm1)
            mask_eff_lo = ops.subtract(ops.add(mask_crop, push_to_w0), push_to_w1)
            mask_up = _ov_resize_nchw(ops, mask_eff_lo, out_h, out_w, "linear", "align_corners")
            if with_err_tiles:
                clean_w_lo = ops.multiply(one_m_wm0, one_m_wm1)
                clean_w_up = _ov_resize_nchw(ops, clean_w_lo, out_h, out_w, "linear", "align_corners")
        else:
            mask_src = (
                mask_crop
                if (flow_h == out_h and flow_w == out_w)
                else _ov_resize_nchw(ops, mask_crop, out_h, out_w, "linear", "align_corners")
            )
            wm0_up = _ov_resize_nchw(ops, wm0, out_h, out_w, "linear", "align_corners")
            wm1_up = _ov_resize_nchw(ops, wm1, out_h, out_w, "linear", "align_corners")
            one_m_mask = ops.subtract(one, mask_src)
            one_m_wm0_up = ops.subtract(one, wm0_up)
            one_m_wm1_up = ops.subtract(one, wm1_up)
            push_to_w0 = ops.multiply(ops.multiply(one_m_mask, wm1_up), one_m_wm0_up)
            push_to_w1 = ops.multiply(ops.multiply(mask_src, wm0_up), one_m_wm1_up)
            mask_up = ops.subtract(ops.add(mask_src, push_to_w0), push_to_w1)
            if with_err_tiles:
                clean_w_up = ops.multiply(one_m_wm0_up, one_m_wm1_up)
    else:
        mask_up = (
            mask_crop
            if (flow_h == out_h and flow_w == out_w)
            else _ov_resize_nchw(ops, mask_crop, out_h, out_w, "linear", "align_corners")
        )

    if flow_h == out_h and flow_w == out_w:
        flow_norm = flow_lo_norm
    else:
        flow_norm = _ov_resize_nchw(ops, flow_lo_norm, out_h, out_w, "linear", "align_corners")

    gx = np.linspace(-1.0, 1.0, out_w, dtype=np.float32)
    gy = np.linspace(-1.0, 1.0, out_h, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    base_grid = np.stack([xx, yy], axis=0)[None, ...]
    grid_nchw = ops.add(ops.constant(base_grid), flow_norm)
    grid_nhwc = ops.transpose(grid_nchw, perm_nhwc)

    imgs_2 = ops.concat([i0, i1], axis=0)
    warped = ops.grid_sample(
        imgs_2,
        grid_nhwc,
        {"align_corners": True, "mode": "bilinear", "padding_mode": "border"},
    )
    w0, w1 = ops.split(warped, ops.constant(np.array(0, dtype=np.int64)), 2).outputs()
    blended = ops.add(ops.multiply(w0, mask_up), ops.multiply(w1, ops.subtract(one, mask_up)))
    out_255 = ops.clamp(
        ops.multiply(blended, ops.constant(np.array(255.0, dtype=np.float32))), 0.0, 255.0
    )
    out_u8 = ops.convert(ops.round(out_255, "half_to_even"), "u8")
    out_nhwc = ops.transpose(out_u8, perm_nhwc)

    if not with_err_tiles:
        return [out_nhwc.output(0)]

    # GPU per-64x64-tile Weber-normalized error telemetry:
    # ch0 = blend_err, ch1 = warp_err ([1, 2, tile_h, tile_w] f32)
    ch_ax = ops.constant(np.array([1], dtype=np.int64))
    raw_diff = ops.reduce_mean(ops.abs(ops.subtract(w0, w1)), ch_ax, keep_dims=True)
    lmax = ops.reduce_mean(ops.maximum(w0, w1), ch_ax, keep_dims=True)
    denom = ops.maximum(ops.constant(np.array(0.25, dtype=np.float32)), lmax)
    if clean_w_up is not None:
        raw_diff = ops.multiply(raw_diff, clean_w_up)
    warp_err = ops.divide(raw_diff, denom)
    two = ops.constant(np.array(2.0, dtype=np.float32))
    blend_weight = ops.subtract(one, ops.abs(ops.subtract(ops.multiply(two, mask_up), one)))
    blend_err = ops.multiply(warp_err, blend_weight)
    err_2ch = ops.concat([blend_err, warp_err], axis=1)

    pad_b = (-out_h) % 64
    pad_r = (-out_w) % 64
    if pad_b > 0 or pad_r > 0:
        err_pad = ops.pad(
            err_2ch,
            ops.constant(np.array([0, 0, 0, 0], dtype=np.int64)),
            ops.constant(np.array([0, 0, pad_b, pad_r], dtype=np.int64)),
            "edge",
        )
    else:
        err_pad = err_2ch

    pool1 = ops.avg_pool(
        err_pad,
        strides=[8, 8],
        pads_begin=[0, 0],
        pads_end=[0, 0],
        kernel_shape=[8, 8],
        exclude_pad=True,
    )
    err_tiles = ops.avg_pool(
        pool1,
        strides=[8, 8],
        pads_begin=[0, 0],
        pads_end=[0, 0],
        kernel_shape=[8, 8],
        exclude_pad=True,
    )
    return [out_nhwc.output(0), err_tiles.output(0)]


def build_native_rife_model(
    onnx_path: str,
    out_h: int,
    out_w: int,
    flow_h: int,
    flow_w: int,
    with_err_tiles: bool = False,
    core=None,
    name_prefix: str = "rife_v425",
):
    """Build fused native-resolution RIFE graph with Formula B disocclusion and optional err_tiles."""
    import openvino as ov
    from openvino import opset13 as ops

    if core is None:
        core = ov.Core()
    base = core.read_model(onnx_path)
    flow_node = mask_node = None
    for op in base.get_ordered_ops():
        name = op.get_friendly_name()
        if name == "/Add_7":
            flow_node = op
        elif name == "/Sigmoid":
            mask_node = op
    if flow_node is None or mask_node is None:
        raise RuntimeError("Unexpected RIFE ONNX graph (missing /Add_7 or /Sigmoid)")

    sub = ov.Model([flow_node.output(0), mask_node.output(0)], base.get_parameters(), "rife_flow")
    sub.reshape({sub.inputs[0]: [1, 7, flow_h, flow_w]})

    img0_u8 = ops.parameter([1, out_h, out_w, 3], np.uint8, name="img0")
    img1_u8 = ops.parameter([1, out_h, out_w, 3], np.uint8, name="img1")
    ts_in = ops.parameter([1, 1, 1, 1], np.float32, name="timestep")
    m0_u8 = ops.parameter([1, 1, out_h // 2, out_w // 2], np.uint8, name="m0")
    m1_u8 = ops.parameter([1, 1, out_h // 2, out_w // 2], np.uint8, name="m1")

    c_255 = ops.constant(np.array(1.0 / 255.0, dtype=np.float32))
    perm_nchw = ops.constant(np.array([0, 3, 1, 2], dtype=np.int64))

    i0 = ops.multiply(ops.transpose(ops.convert(img0_u8, "f32"), perm_nchw), c_255)
    i1 = ops.multiply(ops.transpose(ops.convert(img1_u8, "f32"), perm_nchw), c_255)

    if flow_h == out_h and flow_w == out_w:
        i0_lo, i1_lo = i0, i1
    else:
        i0_lo = _ov_resize_nchw(ops, i0, flow_h, flow_w)
        i1_lo = _ov_resize_nchw(ops, i1, flow_h, flow_w)

    t_map = ops.broadcast(ts_in, ops.constant(np.array([1, 1, flow_h, flow_w], dtype=np.int64)))
    net_in = ops.concat([i0_lo, i1_lo, t_map], axis=1)

    old_param = sub.get_parameters()[0]
    for target_inp in list(old_param.output(0).get_target_inputs()):
        target_inp.replace_source_output(net_in.output(0))

    outs = _build_warp_and_err_outputs(
        ops,
        i0,
        i1,
        flow_node,
        mask_node,
        out_h,
        out_w,
        flow_h,
        flow_w,
        with_err_tiles=with_err_tiles,
        m0_u8=m0_u8,
        m1_u8=m1_u8,
    )
    tag = "_err" if with_err_tiles else ""
    fused = ov.Model(
        outs,
        [img0_u8, img1_u8, ts_in, m0_u8, m1_u8],
        f"{name_prefix}_sub3{tag}_{out_w}x{out_h}_f{flow_w}x{flow_h}",
    )
    fused.validate_nodes_and_infer_types()
    return core, fused


def build_split_lite_models(
    onnx_path: str,
    out_h: int,
    out_w: int,
    flow_h: int,
    flow_w: int,
    core=None,
    feat_dtype=np.float16,
):
    """Split RIFE v4.25-lite into a cached per-frame `/encode` model and a flow+warp+err_tiles model."""
    import openvino as ov
    from openvino import opset13 as ops

    if core is None:
        core = ov.Core()

    pad_h = ((flow_h + 127) // 128) * 128
    pad_w = ((flow_w + 127) // 128) * 128
    pad_b = pad_h - flow_h
    pad_r = pad_w - flow_w
    ov_dtype = "f16" if feat_dtype == np.float16 else "f32"

    # Model 1: Single-frame encoder (runs ONCE per unique source frame)
    base_enc = core.read_model(onnx_path)
    enc_in_op = enc_out_op = None
    for op in base_enc.get_ordered_ops():
        name = op.get_friendly_name()
        if name == "/encode/cnn0/Conv/WithoutBiases":
            enc_in_op = op
        elif name == "/encode/cnn3/ConvTranspose":
            enc_out_op = op
    if enc_in_op is None or enc_out_op is None:
        raise RuntimeError("Unexpected RIFE lite ONNX graph (missing /encode nodes)")

    img_u8 = ops.parameter([1, out_h, out_w, 3], np.uint8, name="img")
    c_255 = ops.constant(np.array(1.0 / 255.0, dtype=np.float32))
    perm_nchw = ops.constant(np.array([0, 3, 1, 2], dtype=np.int64))
    img_f = ops.multiply(ops.transpose(ops.convert(img_u8, "f32"), perm_nchw), c_255)
    img_lo = img_f if (flow_h == out_h and flow_w == out_w) else _ov_resize_nchw(ops, img_f, flow_h, flow_w)
    if pad_b > 0 or pad_r > 0:
        img_lo_pad = ops.pad(
            img_lo,
            ops.constant(np.array([0, 0, 0, 0], dtype=np.int64)),
            ops.constant(np.array([0, 0, pad_b, pad_r], dtype=np.int64)),
            "reflect",
        )
    else:
        img_lo_pad = img_lo

    enc_in_op.input(0).replace_source_output(img_lo_pad.output(0))
    out_img_pad = ops.convert(img_lo_pad, ov_dtype).output(0) if ov_dtype != "f32" else img_lo_pad.output(0)
    out_feat_pad = (
        ops.convert(enc_out_op.output(0), ov_dtype).output(0) if ov_dtype != "f32" else enc_out_op.output(0)
    )
    encode_model = ov.Model(
        [out_img_pad, out_feat_pad],
        [img_u8],
        f"rife_v425_lite_enc_{ov_dtype}_{out_w}x{out_h}_f{flow_w}x{flow_h}",
    )
    encode_model.validate_nodes_and_infer_types()

    # Model 2: Flow + native warp + GPU disocclusion un-ghosting + err_tiles (bypasses /encode)
    base_flow = core.read_model(onnx_path)
    base_flow.reshape({base_flow.inputs[0]: [1, 7, flow_h, flow_w]})
    pad_op = enc_out_op2 = flow_node = mask_node = None
    for op in base_flow.get_ordered_ops():
        name = op.get_friendly_name()
        if name == "/Pad":
            pad_op = op
        elif name == "/encode/cnn3/ConvTranspose":
            enc_out_op2 = op
        elif name == "/Add_7":
            flow_node = op
        elif name == "/Sigmoid":
            mask_node = op
    if any(x is None for x in (pad_op, enc_out_op2, flow_node, mask_node)):
        raise RuntimeError("Unexpected RIFE lite ONNX graph (missing /Pad, /encode, /Add_7, or /Sigmoid)")

    img0_u8 = ops.parameter([1, out_h, out_w, 3], np.uint8, name="img0")
    img1_u8 = ops.parameter([1, out_h, out_w, 3], np.uint8, name="img1")
    img0_lo_p = ops.parameter([1, 3, pad_h, pad_w], feat_dtype, name="img0_lo_pad")
    img1_lo_p = ops.parameter([1, 3, pad_h, pad_w], feat_dtype, name="img1_lo_pad")
    feat0_p = ops.parameter([1, 4, pad_h, pad_w], feat_dtype, name="feat0_pad")
    feat1_p = ops.parameter([1, 4, pad_h, pad_w], feat_dtype, name="feat1_pad")
    ts_in = ops.parameter([1, 1, 1, 1], np.float32, name="timestep")
    m0_u8 = ops.parameter([1, 1, out_h // 2, out_w // 2], np.uint8, name="m0")
    m1_u8 = ops.parameter([1, 1, out_h // 2, out_w // 2], np.uint8, name="m1")

    img0_lo_f = ops.convert(img0_lo_p, "f32") if ov_dtype != "f32" else img0_lo_p
    img1_lo_f = ops.convert(img1_lo_p, "f32") if ov_dtype != "f32" else img1_lo_p
    feat0_f = ops.convert(feat0_p, "f32") if ov_dtype != "f32" else feat0_p
    feat1_f = ops.convert(feat1_p, "f32") if ov_dtype != "f32" else feat1_p

    t_map_pad = ops.broadcast(ts_in, ops.constant(np.array([1, 1, pad_h, pad_w], dtype=np.int64)))
    padded_7 = ops.concat([img0_lo_f, img1_lo_f, t_map_pad], axis=1)
    for target_inp in list(pad_op.output(0).get_target_inputs()):
        target_inp.replace_source_output(padded_7.output(0))

    feat_2 = ops.concat([feat0_f, feat1_f], axis=0)
    for target_inp in list(enc_out_op2.output(0).get_target_inputs()):
        target_inp.replace_source_output(feat_2.output(0))

    c_255_b = ops.constant(np.array(1.0 / 255.0, dtype=np.float32))
    perm_nchw_b = ops.constant(np.array([0, 3, 1, 2], dtype=np.int64))
    i0 = ops.multiply(ops.transpose(ops.convert(img0_u8, "f32"), perm_nchw_b), c_255_b)
    i1 = ops.multiply(ops.transpose(ops.convert(img1_u8, "f32"), perm_nchw_b), c_255_b)

    outs = _build_warp_and_err_outputs(
        ops,
        i0,
        i1,
        flow_node,
        mask_node,
        out_h,
        out_w,
        flow_h,
        flow_w,
        with_err_tiles=True,
        m0_u8=m0_u8,
        m1_u8=m1_u8,
    )
    flow_warp_model = ov.Model(
        outs,
        [img0_u8, img1_u8, img0_lo_p, img1_lo_p, feat0_p, feat1_p, ts_in, m0_u8, m1_u8],
        f"rife_v425_lite_fw_sub3_{ov_dtype}_err_{out_w}x{out_h}_f{flow_w}x{flow_h}",
    )
    flow_warp_model.validate_nodes_and_infer_types()
    return core, encode_model, flow_warp_model
