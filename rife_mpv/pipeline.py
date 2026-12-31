"""End-to-end VAAPI decode -> OpenVINO RIFE Hybrid GPU pipeline -> hevc_vaapi / mpv orchestrator."""

from __future__ import annotations

import argparse
from collections import OrderedDict, deque
import fractions
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import numpy as np

from .config import (
    CACHE_DIR,
    CAS_SHADER,
    DUP_HOT_THRESH,
    DUP_MEAN_THRESH,
    ENCODE_CACHE_MAX,
    FFMPEG_BIN,
    FFPROBE_BIN,
    HEAVY_MODEL_PATH,
    HUD_SCRIPT,
    MIN_TMP_FREE_BYTES,
    MODEL_PATH,
    MPV_BIN,
    TILE_EXTREME_BLEND_KIN_GATE,
    TILE_EXTREME_BLEND_THRESH,
    TILE_EXTREME_DISP_THRESH,
    TILE_EXTREME_KIN_BLEND_GATE,
    TILE_EXTREME_KIN_THRESH,
    TILE_EXTREME_RAW_BLEND_DISP_GATE,
    TILE_EXTREME_RAW_BLEND_DISP_THRESH,
    TILE_EXTREME_RAW_BLEND_HEAVY_SCALE,
    TILE_EXTREME_RAW_BLEND_KIN_GATE,
    TILE_EXTREME_RAW_BLEND_THRESH,
    TILE_EXTREME_WARP_BLEND_GATE,
    TILE_EXTREME_WARP_THRESH,
    TILE_HEAVY_BLEND_KIN_GATE,
    TILE_HEAVY_BLEND_THRESH,
    TILE_HEAVY_DISP_THRESH,
    TILE_HEAVY_KIN_BLEND_GATE,
    TILE_HEAVY_KIN_THRESH,
    TILE_HEAVY_RAW_BLEND_KIN_GATE,
    TILE_HEAVY_RAW_BLEND_THRESH,
    TILE_HEAVY_WARP_BLEND_GATE,
    TILE_HEAVY_WARP_THRESH,
    VAAPI_DEV,
)
from .media import (
    fallback_to_standard_mpv,
    ffmpeg_http_input_flags,
    is_http_url,
    is_monotonic_fade_dup,
    is_scene_cut,
    mpv_window_args,
    notify,
    pair_metrics,
    probe_http_direct,
    probe_media,
    resolve_ytdlp_to_ram,
    safe_close_fd,
    terminate_proc,
    tmp_free_bytes,
    write_handoff,
    write_status_file,
)
from .models import (
    build_native_rife_model,
    build_ov_compile_props,
    build_split_rife_models,
    pick_flow_dims,
)
from .subtitle import (
    SubtitleTracker,
    composite_verified_sub_inplace,
    compute_subtitle_roi,
)


_MKV_CLUSTER_ID = b"\x1f\x43\xb6\x75"
_VAAPI_MAIN10_CACHE: Dict[str, bool] = {}
_ENCODER_ERROR_LOG = os.path.join(
    os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state"),
    "rife-openvino",
    "last-encoder-error.log",
)


def _probe_video_color(
    path: str, referrer: Optional[str] = None, user_agent: Optional[str] = None
) -> Tuple[str, str, str]:
    """Probe primary video stream (color_space, color_range, pix_fmt) as lowercase strings."""
    argv = [FFPROBE_BIN, "-v", "error"]
    if is_http_url(path):
        if referrer:
            argv.extend(["-headers", f"Referer: {referrer}\r\n"])
        if user_agent:
            argv.extend(["-user_agent", user_agent])
    argv.extend([
        "-select_streams", "v:0",
        "-show_entries", "stream=color_space,color_range,pix_fmt",
        "-of", "json",
        "--", path,
    ])
    try:
        raw = subprocess.check_output(argv, stderr=subprocess.DEVNULL, text=True, timeout=10)
        streams = json.loads(raw).get("streams") or []
        if not streams:
            return "", "", ""
        st = streams[0]
        return (
            str(st.get("color_space") or "").strip().lower(),
            str(st.get("color_range") or "").strip().lower(),
            str(st.get("pix_fmt") or "").strip().lower(),
        )
    except Exception:
        return "", "", ""


def _vaapi_hevc_main10_supported(vaapi_dev: str) -> bool:
    """Fast cached 1-frame VA-API probe for 10-bit p010 HEVC Main 10 hardware encoding."""
    cached = _VAAPI_MAIN10_CACHE.get(vaapi_dev)
    if cached is not None:
        return cached
    argv = [
        FFMPEG_BIN, "-v", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.04",
        "-vaapi_device", vaapi_dev,
        "-vf", "format=p010,hwupload",
        "-frames:v", "1",
        "-c:v", "hevc_vaapi", "-profile:v", "main10", "-qp", "14",
        "-f", "null", "-",
    ]
    supported = False
    try:
        res = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            check=False,
        )
        supported = res.returncode == 0
    except Exception:
        supported = False
    _VAAPI_MAIN10_CACHE[vaapi_dev] = supported
    return supported


def _save_encoder_error_log(
    enc_argv: List[str], returncode: Optional[int], stderr_lines: Deque[str], detail: str = ""
) -> str:
    """Persist bounded encoder stderr + diagnostics for post-mortem debugging."""
    body_lines = [
        f"timestamp={time.strftime('%Y-%m-%dT%H:%M:%S%z')}",
        f"returncode={returncode}",
        f"argv={' '.join(enc_argv)}",
    ]
    if detail:
        body_lines.append(f"detail={detail}")
    if stderr_lines:
        body_lines.append("--- stderr ---")
        body_lines.extend(stderr_lines)
    content = "\n".join(body_lines) + "\n"
    try:
        os.makedirs(os.path.dirname(_ENCODER_ERROR_LOG), exist_ok=True)
        tmp = _ENCODER_ERROR_LOG + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, _ENCODER_ERROR_LOG)
    except Exception:
        pass
    return _ENCODER_ERROR_LOG


class SpeedEstimator:
    """Steady-state render speed estimator immune to startup JIT stalls and held title cards.

    Tracks post-warmup (wall_t, rendered_vid_sec) samples over a 30s long window and a 6s
    recent window, takes conservative min(long, short) smoothed via EMA, and resets the
    measurement anchor if an initial held/static title card finishes and real RIFE frames begin.
    """

    def __init__(
        self,
        t_loop_start: float,
        dst_fps: float,
        warmup_wall: float = 1.0,
        long_window: float = 30.0,
        short_window: float = 6.0,
        ema_alpha: float = 0.30,
    ) -> None:
        self.t_loop_start = t_loop_start
        self.dst_fps = max(1.0, float(dst_fps))
        self.warmup_wall = warmup_wall
        self.long_window = long_window
        self.short_window = short_window
        self.ema_alpha = ema_alpha
        self._samples: Deque[Tuple[float, float]] = deque()
        self._ema: Optional[float] = None
        self._safe_ema: Optional[float] = None
        self._seen_rife = False
        self._rife_start_wall: Optional[float] = None

    def update(self, now: float, vid_sec: float, rife_frames: int) -> Tuple[float, float, bool]:
        """Record a sample and return (steady_speed, safe_speed, speed_ready)."""
        wall_elapsed = max(0.01, now - self.t_loop_start)

        if rife_frames > 0 and not self._seen_rife:
            self._seen_rife = True
            self._rife_start_wall = now
            if vid_sec > 2.0 and len(self._samples) > 0:
                self._samples.clear()
                self._ema = None
                self._safe_ema = None

        if vid_sec > 0.0 and wall_elapsed >= self.warmup_wall:
            self._samples.append((now, vid_sec))
            cutoff = now - self.long_window
            while len(self._samples) > 2 and self._samples[1][0] < cutoff:
                self._samples.popleft()

        speed = 0.0
        speed_safe = 0.0
        if len(self._samples) >= 2 and (self._samples[-1][0] - self._samples[0][0]) >= 1.5:
            t0, v0 = self._samples[0]
            tn, vn = self._samples[-1]
            long_speed = max(0.0, (vn - v0) / max(0.01, tn - t0))

            short_speed = long_speed
            target_t = tn - self.short_window
            best = None
            for ts, vs in self._samples:
                if tn - ts >= 3.5:
                    best = (ts, vs)
                if ts >= target_t:
                    break
            if best is not None and (tn - best[0]) >= 3.5:
                short_speed = max(0.0, (vn - best[1]) / (tn - best[0]))

            raw_steady = min(long_speed, short_speed)
            if self._ema is None:
                self._ema = raw_steady
            else:
                self._ema = self.ema_alpha * raw_steady + (1.0 - self.ema_alpha) * self._ema
            speed = self._ema

            if self._safe_ema is None:
                self._safe_ema = raw_steady
            else:
                alpha_safe = 0.35 if raw_steady < self._safe_ema else 0.04
                self._safe_ema = alpha_safe * raw_steady + (1.0 - alpha_safe) * self._safe_ema
            speed_safe = self._safe_ema
        elif vid_sec > 0.0:
            speed = vid_sec / wall_elapsed
            speed_safe = speed

        has_real_rife = (
            rife_frames >= int(self.dst_fps * 2.0)
            and self._rife_start_wall is not None
            and (now - self._rife_start_wall) >= 3.0
        )
        speed_ready = (
            vid_sec >= 6.0
            and wall_elapsed >= 4.0
            and len(self._samples) >= 2
            and (self._samples[-1][0] - self._samples[0][0]) >= 3.0
            and (has_real_rife or wall_elapsed >= 12.0)
        )
        return round(speed, 2), round(speed_safe, 2), speed_ready


def run_pipeline(args: argparse.Namespace) -> int:
    write_handoff(args.handoff_file, "starting")
    os.makedirs(CACHE_DIR, exist_ok=True)
    if tmp_free_bytes() < MIN_TMP_FREE_BYTES:
        return fallback_to_standard_mpv(args, "Low free /tmp memory — falling back to native 24p")

    if not os.path.isfile(MODEL_PATH):
        msg = f"RIFE model not found at {MODEL_PATH} (run scripts/download-models.sh)"
        if args.headless_out or args.prewarm_only:
            sys.stderr.write(msg + "\n")
            return 1
        return fallback_to_standard_mpv(args, msg)

    workdir = tempfile.mkdtemp(prefix="rife-mpv-", dir="/tmp")
    os.chmod(workdir, 0o700)
    stop_event = threading.Event()
    dec_proc: Optional[subprocess.Popen] = None
    enc_proc: Optional[subprocess.Popen] = None
    mpv_proc: Optional[subprocess.Popen] = None
    sub_tracker: Optional[SubtitleTracker] = None
    open_fds: List[int] = []
    handoff_ready = False
    user_signal = False

    def on_signal(_signum, _frame):
        nonlocal user_signal
        user_signal = True
        stop_event.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    try:
        display_title = args.title or (
            urlsplit(args.source).hostname if is_http_url(args.source) else os.path.basename(args.source)
        ) or "Anime"
        target_int = int(args.target_fps)
        device = args.device
        explicit_buf = args.buffer_secs is not None
        min_buf = 14 if target_int <= 30 else 20
        buf_secs = max(1, int(args.buffer_secs)) if explicit_buf else (18 if target_int <= 30 else 25)
        max_buf = max(min_buf, int(args.max_buffer))
        max_wait = max(10, int(args.max_wait))
        start_offset = float(args.start) if (args.start is not None and args.start >= 3.0) else 0.0
        nid = 0

        if is_http_url(args.source):
            if probe_http_direct(args.source, args.referrer, args.user_agent):
                # Instant direct HTTP streaming over ONE connection (zero download wait)
                src_path = args.source
            else:
                src_path, nid = resolve_ytdlp_to_ram(
                    args.source, workdir, args.referrer, args.user_agent,
                    display_title, nid, bool(args.headless_out)
                )
                if not src_path:
                    shutil.rmtree(workdir, ignore_errors=True)
                    return fallback_to_standard_mpv(args, "Unable to load stream — falling back to native 24p")
        else:
            src_path = args.source
            if not os.path.isfile(src_path):
                raise FileNotFoundError(f"Input file not found: {src_path}")

        meta = probe_media(src_path, args.referrer, args.user_agent)
        src_w, src_h, src_fps, has_aux = meta["width"], meta["height"], meta["fps"], meta["has_aux"]
        dur = meta.get("duration")
        remaining_sec = max(0.0, float(dur) - start_offset) if (dur is not None and dur > 0) else 0.0
        if remaining_sec > 0.0 and not explicit_buf:
            buf_secs = min(buf_secs, max(1, int(math.ceil(remaining_sec))))

        # Auto-bypass if already high-FPS or > 4K
        if float(src_fps) >= max(38.0, float(target_int) - 1.0) or src_h > 2160 or src_w < 128 or src_h < 128:
            shutil.rmtree(workdir, ignore_errors=True)
            return fallback_to_standard_mpv(args, f"Already {float(src_fps):.0f} fps — AI RIFE auto-bypassed")

        out_w = src_w & ~1
        out_h = src_h & ~1
        flow_h, flow_w = pick_flow_dims(out_h, out_w)

        if src_fps.denominator == 1001:
            dst_fps = fractions.Fraction(target_int * 1000, 1001)
        else:
            dst_fps = fractions.Fraction(target_int, 1)
        dst_fps_str = f"{dst_fps.numerator}/{dst_fps.denominator}"
        src_fps_str = f"{src_fps.numerator}/{src_fps.denominator}"

        if not args.headless_out and not args.prewarm_only:
            nid = notify(
                f"AI RIFE {target_int}fps — Starting",
                f"{display_title}\nNative {out_w}×{out_h} → {target_int} fps (OpenVINO {device})",
                nid,
            )

        t_pipeline_start = time.monotonic()
        import openvino as ov

        core = ov.Core()
        core.set_property({"CACHE_DIR": CACHE_DIR})

        use_split_encode = True
        encode_req = None
        feat_dtype = np.float16 if device.upper().startswith("GPU") else np.float32
        tier1_is_heavy = (out_h <= 720) and (not args.no_heavy) and os.path.isfile(HEAVY_MODEL_PATH)
        tier1_path = HEAVY_MODEL_PATH if tier1_is_heavy else MODEL_PATH
        tier1_pad = 64 if tier1_is_heavy else 128
        tier1_prefix = "rife_v425_heavy" if tier1_is_heavy else "rife_v425_lite"
        try:
            _, encode_model, tier1_model = build_split_rife_models(
                tier1_path,
                out_h,
                out_w,
                flow_h,
                flow_w,
                core=core,
                feat_dtype=feat_dtype,
                pad_align=tier1_pad,
                with_err_tiles=True,
                name_prefix=tier1_prefix,
            )
            encode_compiled = core.compile_model(
                encode_model,
                device,
                build_ov_compile_props(device, "LATENCY"),
            )
            compiled = core.compile_model(
                tier1_model,
                device,
                build_ov_compile_props(device, "THROUGHPUT"),
            )
            encode_req = encode_compiled.create_infer_request()
        except Exception as exc:
            sys.stderr.write(f"Split /encode fallback to unsplit {tier1_prefix}: {exc}\n")
            use_split_encode = False
            _, tier1_model = build_native_rife_model(
                tier1_path,
                out_h,
                out_w,
                flow_h,
                flow_w,
                with_err_tiles=True,
                core=core,
                name_prefix=tier1_prefix,
            )
            compiled = core.compile_model(
                tier1_model,
                device,
                build_ov_compile_props(device, "THROUGHPUT"),
            )

        heavy_req = None
        heavy_encode_req = None
        use_split_heavy = False
        if (not tier1_is_heavy) and (not args.no_heavy) and os.path.isfile(HEAVY_MODEL_PATH):
            try:
                _, h_enc_model, h_fw_model = build_split_rife_models(
                    HEAVY_MODEL_PATH,
                    out_h,
                    out_w,
                    flow_h,
                    flow_w,
                    core=core,
                    feat_dtype=feat_dtype,
                    pad_align=64,
                    with_err_tiles=False,
                    name_prefix="rife_v425_heavy",
                )
                h_enc_compiled = core.compile_model(
                    h_enc_model,
                    device,
                    build_ov_compile_props(device, "LATENCY"),
                )
                h_fw_compiled = core.compile_model(
                    h_fw_model,
                    device,
                    build_ov_compile_props(device, "LATENCY"),
                )
                heavy_encode_req = h_enc_compiled.create_infer_request()
                heavy_req = h_fw_compiled.create_infer_request()
                use_split_heavy = True
            except Exception as exc_split:
                sys.stderr.write(f"Split heavy fallback to unsplit heavy ({exc_split})\n")
                try:
                    _, heavy_model = build_native_rife_model(
                        HEAVY_MODEL_PATH,
                        out_h,
                        out_w,
                        flow_h,
                        flow_w,
                        with_err_tiles=False,
                        core=core,
                        name_prefix="rife_v425_heavy",
                    )
                    heavy_compiled = core.compile_model(
                        heavy_model,
                        device,
                        build_ov_compile_props(device, "LATENCY"),
                    )
                    heavy_req = heavy_compiled.create_infer_request()
                except Exception as exc:
                    sys.stderr.write(f"Heavy fallback model disabled ({exc})\n")
                    heavy_req = None

        hybrid_active = tier1_is_heavy or (heavy_req is not None)

        t_compile_done = time.monotonic()
        if args.prewarm_only:
            return 0

        status_file = os.path.join(workdir, "status.json")
        source_meta_file = os.path.join(workdir, "source.json")
        mpv_cache_dir = os.path.join(workdir, "mpv-cache")
        os.makedirs(mpv_cache_dir, exist_ok=True)
        write_status_file(
            status_file,
            {
                "res": f"{out_w}×{out_h}",
                "fps_label": f"{target_int}fps",
                "speed": 0.0,
                "speed_safe": 0.0,
                "speed_ready": False,
                "rendered_sec": 0.0,
                "remaining_sec": round(remaining_sec, 1),
                "explicit_buf": explicit_buf,
                "min_buf": min_buf,
                "max_buf": max_buf,
                "max_wait": max_wait,
                "hybrid": hybrid_active,
                "tier1": "heavy" if tier1_is_heavy else "lite",
                "heavy_frames": 0,
                "sub_guards": 0,
                "eof": False,
            },
        )
        write_status_file(
            source_meta_file,
            {
                "source": args.source,
                "referrer": args.referrer,
                "user_agent": args.user_agent,
                "title": args.title,
                "target_fps": target_int,
                "start_offset": start_offset,
            },
        )

        # Single-connection decoder: outputs BOTH rawvideo (pipe:1) AND audio+subs (pipe:<aud_w>)
        # Python memory queue relays audio+subs -> enc_proc with zero deadlock & zero dual-HTTP.
        aud_dec_r = aud_dec_w = aud_enc_r = aud_enc_w = -1
        dec_pass_fds: List[int] = []
        enc_pass_fds: List[int] = []
        if has_aux:
            aud_dec_r, aud_dec_w = os.pipe()
            aud_enc_r, aud_enc_w = os.pipe()
            open_fds.extend([aud_dec_r, aud_dec_w, aud_enc_r, aud_enc_w])
            dec_pass_fds.append(aud_dec_w)
            enc_pass_fds.append(aud_enc_r)

        use_vaapi = os.path.exists(VAAPI_DEV)
        dec_argv = [FFMPEG_BIN, "-v", "error", "-nostdin"]
        if use_vaapi:
            dec_argv.extend(["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV])
        if is_http_url(src_path):
            dec_argv.extend(ffmpeg_http_input_flags(args.referrer, args.user_agent))

        if args.start is not None and args.start >= 3.0:
            if args.start > 10.0:
                dec_argv.extend(["-ss", f"{args.start - 10.0:.3f}", "-i", src_path, "-ss", "10.000"])
            else:
                dec_argv.extend(["-i", src_path, "-ss", f"{args.start:.3f}"])
        else:
            dec_argv.extend(["-i", src_path])

        cspace = "bt709" if out_h >= 720 else "smpte170m"
        src_cspace = str(meta.get("color_space") or "").strip().lower()
        src_crange = str(meta.get("color_range") or "").strip().lower()
        src_pix_fmt = str(meta.get("pix_fmt") or "").strip().lower()
        if not src_pix_fmt:
            src_cspace, src_crange, src_pix_fmt = _probe_video_color(
                src_path, args.referrer, args.user_agent
            )

        is_rgb_src = any(tok in src_pix_fmt for tok in ("rgb", "bgr", "gbr"))
        if is_rgb_src:
            dec_vf = (
                f"scale={out_w}:{out_h}:flags=accurate_rnd"
                if (out_w != src_w or out_h != src_h)
                else "null"
            )
        else:
            dec_scale_opts: List[str] = []
            if out_w != src_w or out_h != src_h:
                dec_scale_opts.extend([f"w={out_w}", f"h={out_h}"])
            if src_cspace in ("", "unknown", "reserved", "unspecified"):
                dec_scale_opts.append(f"in_color_matrix={cspace}")
            if src_crange in ("pc", "jpeg", "full") or src_pix_fmt.startswith("yuvj"):
                dec_scale_opts.append("in_range=full")
            else:
                dec_scale_opts.append("in_range=tv")
            dec_scale_opts.extend(["out_range=full", "flags=accurate_rnd+full_chroma_int"])
            dec_vf = "scale=" + ":".join(dec_scale_opts)

        # Output 1: video frames -> stdout
        dec_argv.extend([
            "-map", "0:v:0",
            "-fps_mode", "cfr", "-r", src_fps_str,
            "-vf", dec_vf,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ])
        # Output 2: lossless audio + subtitles -> aud_dec_w (exact same seek point)
        if has_aux:
            if args.start is not None and args.start >= 3.0:
                rem = 10.0 if args.start > 10.0 else args.start
                dec_argv.extend(["-ss", f"{rem:.3f}"])
            dec_argv.extend([
                "-map", "0:a?", "-map", "0:s?",
                "-c", "copy",
                "-f", "matroska", f"pipe:{aud_dec_w}",
            ])

        dec_proc = subprocess.Popen(
            dec_argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            pass_fds=tuple(dec_pass_fds),
        )
        if has_aux:
            safe_close_fd(aud_dec_w)
            open_fds.remove(aud_dec_w)
            aud_dec_w = -1

        # Hardware hevc_vaapi encoder (or software fallback when VA-API device is absent) + audio/sub muxer
        enc_argv = [
            FFMPEG_BIN, "-y", "-v", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{out_w}x{out_h}", "-r", dst_fps_str, "-i", "pipe:0",
        ]
        if has_aux:
            enc_argv.extend(["-f", "matroska", "-i", f"pipe:{aud_enc_r}"])
            enc_argv.extend(["-map", "0:v:0", "-map", "1:a?", "-map", "1:s?"])
        else:
            enc_argv.extend(["-map", "0:v:0"])

        setparams = (
            f"setparams=colorspace={cspace}:color_primaries={cspace}:color_trc={cspace}:range=tv"
        )
        enc_scale = (
            f"scale=in_range=full:out_range=tv:out_color_matrix={cspace}:"
            f"flags=accurate_rnd+full_chroma_int"
        )
        use_vaapi_main10 = use_vaapi and _vaapi_hevc_main10_supported(VAAPI_DEV)
        if use_vaapi:
            if use_vaapi_main10:
                enc_argv.extend([
                    "-vaapi_device", VAAPI_DEV,
                    "-vf", f"{enc_scale},{setparams},format=p010,hwupload",
                    "-c:v", "hevc_vaapi", "-profile:v", "main10", "-qp", "14",
                    "-g", str(target_int * 2), "-bf", "0",
                    "-colorspace", cspace, "-color_primaries", cspace,
                    "-color_trc", cspace, "-color_range", "tv",
                ])
            else:
                enc_argv.extend([
                    "-vaapi_device", VAAPI_DEV,
                    "-vf", f"{enc_scale},{setparams},format=nv12,hwupload",
                    "-c:v", "hevc_vaapi", "-qp", "15",
                    "-g", str(target_int * 2), "-bf", "0",
                    "-colorspace", cspace, "-color_primaries", cspace,
                    "-color_trc", cspace, "-color_range", "tv",
                ])
        else:
            enc_argv.extend([
                "-vf", f"{enc_scale},{setparams},format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                "-g", str(target_int * 2), "-bf", "0",
                "-colorspace", cspace, "-color_primaries", cspace,
                "-color_trc", cspace, "-color_range", "tv",
            ])
        if has_aux:
            enc_argv.extend(["-c:a", "copy", "-c:s", "copy", "-shortest"])
        enc_argv.extend(["-f", "matroska"])

        enc_stderr_ring: Deque[str] = deque(maxlen=64)
        enc_stderr_lock = threading.Lock()
        enc_stderr_thread: Optional[threading.Thread] = None
        mpv_closed_event = threading.Event()
        enc_bytes_out = 0
        enc_relay_thread: Optional[threading.Thread] = None
        relay_init_done = threading.Event()

        def _drain_enc_stderr(pipe: Any) -> None:
            try:
                for raw_line in iter(pipe.readline, b""):
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if line:
                        with enc_stderr_lock:
                            enc_stderr_ring.append(line[:512])
            except Exception:
                pass
            finally:
                try:
                    pipe.close()
                except Exception:
                    pass

        if args.headless_out:
            enc_argv.append(args.headless_out)
            enc_proc = subprocess.Popen(
                enc_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                pass_fds=tuple(enc_pass_fds),
            )
            enc_stderr_thread = threading.Thread(
                target=_drain_enc_stderr, args=(enc_proc.stderr,), daemon=True
            )
            enc_stderr_thread.start()
            relay_init_done.set()
        else:
            enc_argv.append("pipe:1")
            enc_proc = subprocess.Popen(
                enc_argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=tuple(enc_pass_fds),
            )
            enc_stderr_thread = threading.Thread(
                target=_drain_enc_stderr, args=(enc_proc.stderr,), daemon=True
            )
            enc_stderr_thread.start()

            mpv_argv = [
                MPV_BIN,
                "--force-window=immediate",
                "--keep-open=yes",
                f"--force-media-title=[RIFE {target_int}fps] {display_title}",
                "--interpolation=no",
                "--scale=spline36",
                "--cscale=spline36",
                "--dscale=hermite",
            ]
            mpv_argv.extend(mpv_window_args(args))
            if os.path.isfile(CAS_SHADER):
                mpv_argv.append(f"--glsl-shaders={CAS_SHADER}")
            mpv_argv.extend([
                "--cache=yes",
                "--cache-on-disk=yes",
                f"--demuxer-cache-dir={mpv_cache_dir}",
                "--demuxer-seekable-cache=yes",
                "--demuxer-max-bytes=4GiB",
                "--demuxer-max-back-bytes=4GiB",
                "--cache-secs=1800",
                "--demuxer-readahead-secs=1800",
                "--cache-pause=yes",
                "--cache-pause-initial=yes",
                f"--cache-pause-wait={buf_secs}",
                "--save-position-on-quit=no",
            ])
            if os.path.isfile(HUD_SCRIPT):
                mpv_argv.extend([
                    f"--script={HUD_SCRIPT}",
                    f"--script-opts-append=rife_hud-status_file={status_file}",
                    f"--script-opts-append=rife_hud-target_buf={buf_secs}",
                    f"--script-opts-append=rife_hud-min_buf={min_buf}",
                    f"--script-opts-append=rife_hud-max_buf={max_buf}",
                    f"--script-opts-append=rife_hud-max_wait={max_wait}",
                    f"--script-opts-append=rife_hud-explicit_buf={'yes' if explicit_buf else 'no'}",
                ])
            mpv_argv.extend([
                "--script-opts-append=shader_menu-quiet=yes",
                "--script-opts-append=shader_menu-default_idx=2",
                f"--script-opts-append=shader_menu-rife_meta={source_meta_file}",
                "-",
            ])

            def _enc_to_mpv_relay() -> None:
                nonlocal mpv_proc, handoff_ready, enc_bytes_out
                init_buf = bytearray()
                stdout = enc_proc.stdout

                def _spawn_mpv_and_handoff(initial_data: bytes) -> bool:
                    nonlocal mpv_proc, handoff_ready
                    if enc_proc.poll() not in (None, 0):
                        stop_event.set()
                        return False
                    proc = subprocess.Popen(
                        mpv_argv,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    mpv_proc = proc
                    try:
                        proc.stdin.write(initial_data)
                        proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        stop_event.set()
                        return False
                    if proc.poll() is not None or enc_proc.poll() not in (None, 0):
                        stop_event.set()
                        return False
                    handoff_ready = True
                    write_handoff(args.handoff_file, "ready")
                    if args.replace_pid and args.replace_pid > 1 and args.replace_pid != os.getpid():
                        old_pid = int(args.replace_pid)
                        new_mpv = proc

                        def _close_replaced_mpv() -> None:
                            # Wait briefly so the new mpv surface maps on top before closing the old window
                            time.sleep(0.45)
                            if new_mpv.poll() is not None or enc_proc.poll() not in (None, 0):
                                return
                            try:
                                os.kill(old_pid, signal.SIGTERM)
                            except (ProcessLookupError, PermissionError):
                                pass

                        threading.Thread(target=_close_replaced_mpv, daemon=True).start()
                    return True

                try:
                    # Phase 1: Confirm encoder stays alive and produces Matroska header + first Cluster
                    while not stop_event.is_set():
                        chunk = stdout.read1(65536)
                        if not chunk:
                            break
                        init_buf.extend(chunk)
                        enc_bytes_out += len(chunk)
                        cluster_pos = init_buf.find(_MKV_CLUSTER_ID)
                        has_payload = (
                            (cluster_pos >= 0 and len(init_buf) > cluster_pos + 16)
                            or len(init_buf) >= 16384
                        )
                        if has_payload:
                            if not _spawn_mpv_and_handoff(bytes(init_buf)):
                                return
                            init_buf.clear()
                            relay_init_done.set()
                            break

                    if mpv_proc is None:
                        if not stop_event.is_set() and len(init_buf) > 512 and _MKV_CLUSTER_ID in init_buf:
                            try:
                                rc = enc_proc.wait(timeout=2.0)
                            except subprocess.TimeoutExpired:
                                rc = enc_proc.poll()
                            if rc == 0:
                                _spawn_mpv_and_handoff(bytes(init_buf))
                                init_buf.clear()
                        relay_init_done.set()
                        if mpv_proc is None:
                            stop_event.set()
                            return
                        try:
                            mpv_proc.stdin.close()
                        except Exception:
                            pass
                        return

                    # Phase 2: Stream remaining MKV bytes to mpv
                    mpv_stdin = mpv_proc.stdin
                    while not stop_event.is_set():
                        chunk = stdout.read1(65536)
                        if not chunk:
                            break
                        enc_bytes_out += len(chunk)
                        try:
                            mpv_stdin.write(chunk)
                        except (BrokenPipeError, OSError):
                            mpv_closed_event.set()
                            stop_event.set()
                            break
                except OSError:
                    stop_event.set()
                finally:
                    relay_init_done.set()
                    try:
                        stdout.close()
                    except Exception:
                        pass
                    if mpv_proc is not None and mpv_proc.stdin is not None:
                        try:
                            mpv_proc.stdin.close()
                        except Exception:
                            pass

            enc_relay_thread = threading.Thread(target=_enc_to_mpv_relay, daemon=True)
            enc_relay_thread.start()

        if has_aux:
            safe_close_fd(aud_enc_r)
            open_fds.remove(aud_enc_r)
            aud_enc_r = -1

            # Deadlock-proof in-memory audio+sub relay (unbounded queue; ~15 MB/episode max)
            aud_q: "queue.Queue[Optional[bytes]]" = queue.Queue()

            def aud_reader():
                nonlocal aud_dec_r
                try:
                    while not stop_event.is_set():
                        chunk = os.read(aud_dec_r, 65536)
                        if not chunk:
                            break
                        aud_q.put(chunk)
                except OSError:
                    pass
                finally:
                    safe_close_fd(aud_dec_r)
                    if aud_dec_r in open_fds:
                        open_fds.remove(aud_dec_r)
                    aud_dec_r = -1
                    aud_q.put(None)

            def aud_writer():
                nonlocal aud_enc_w
                try:
                    while True:
                        chunk = aud_q.get()
                        if chunk is None:
                            break
                        if stop_event.is_set():
                            continue
                        mv = memoryview(chunk)
                        while len(mv) > 0 and not stop_event.is_set():
                            n = os.write(aud_enc_w, mv)
                            mv = mv[n:]
                except OSError:
                    pass
                finally:
                    safe_close_fd(aud_enc_w)
                    if aud_enc_w in open_fds:
                        open_fds.remove(aud_enc_w)
                    aud_enc_w = -1

            threading.Thread(target=aud_reader, daemon=True).start()
            threading.Thread(target=aud_writer, daemon=True).start()

        # Thread 1: Background video decoder reader
        frame_bytes = out_w * out_h * 3
        dec_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=12)

        def decode_reader():
            try:
                stdout = dec_proc.stdout
                while not stop_event.is_set():
                    buf = bytearray(frame_bytes)
                    mv = memoryview(buf)
                    got = 0
                    while got < frame_bytes:
                        n = stdout.readinto(mv[got:])
                        if not n:
                            break
                        got += n
                    if got < frame_bytes:
                        break
                    arr = np.frombuffer(buf, dtype=np.uint8).reshape(1, out_h, out_w, 3)
                    while not stop_event.is_set():
                        try:
                            dec_q.put(arr, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            finally:
                try:
                    dec_q.put(None, timeout=1.0)
                except Exception:
                    pass

        threading.Thread(target=decode_reader, daemon=True).start()

        # Thread 2: Ordered encoder feeder (zero-copy memoryview write)
        enc_q: "queue.Queue[Optional[Any]]" = queue.Queue(maxsize=12)

        def encode_writer():
            try:
                stdin = enc_proc.stdin
                while True:
                    item = enc_q.get()
                    if item is None:
                        break
                    if stop_event.is_set():
                        continue
                    try:
                        stdin.write(item)
                    except (BrokenPipeError, OSError):
                        stop_event.set()
            finally:
                try:
                    enc_proc.stdin.close()
                except Exception:
                    pass

        enc_thread = threading.Thread(target=encode_writer, daemon=True)
        enc_thread.start()

        write_lock = threading.Lock()
        write_cond = threading.Condition(write_lock)
        pending: Dict[int, Any] = {}
        next_write_seq = 0
        seq_counter = 0
        flushing = False

        stats_lock = threading.Lock()
        stats = {
            "heavy_frames": 0,
            "sub_guards": 0,
            "extreme_bypasses": 0,
            "cut_bypasses": 0,
            "cut_spans": 0,
            "rife_frames": 0,
        }

        def flush_ready_locked():
            nonlocal next_write_seq, flushing
            if flushing:
                return
            flushing = True
            try:
                while next_write_seq in pending:
                    data = pending.pop(next_write_seq)
                    next_write_seq += 1
                    write_cond.notify_all()
                    write_lock.release()
                    try:
                        while not stop_event.is_set():
                            try:
                                enc_q.put(data, timeout=0.2)
                                break
                            except queue.Full:
                                if mpv_proc is not None and mpv_proc.poll() is not None:
                                    mpv_closed_event.set()
                                    stop_event.set()
                                    break
                    finally:
                        write_lock.acquire()
            finally:
                flushing = False

        # Thread 3: Post-check quality gate (5-ch GPU err_tiles + Heavy fallback + full-res alpha-matte subs)
        # Never runs heavy GPU infer inside OpenVINO's AsyncInferQueue C++ callback.
        tile_h = (out_h + 63) // 64
        sub_row_start, sub_y0, sub_y1, sub_x0, sub_x1 = compute_subtitle_roi(out_h, out_w, tile_h)
        res_scale = max(1.0, out_h / 720.0)
        ext_k_gate = TILE_EXTREME_BLEND_KIN_GATE * res_scale
        ext_k_thresh = TILE_EXTREME_KIN_THRESH * res_scale
        ext_d_thresh = TILE_EXTREME_DISP_THRESH * res_scale
        ext_rb_scale = TILE_EXTREME_RAW_BLEND_HEAVY_SCALE if tier1_is_heavy else 1.0
        ext_rb_thresh = TILE_EXTREME_RAW_BLEND_THRESH * ext_rb_scale
        ext_rb_disp_thresh = TILE_EXTREME_RAW_BLEND_DISP_THRESH * ext_rb_scale
        ext_rb_k_gate = TILE_EXTREME_RAW_BLEND_KIN_GATE * res_scale
        ext_rb_d_gate = TILE_EXTREME_RAW_BLEND_DISP_GATE * res_scale
        heavy_k_gate = TILE_HEAVY_BLEND_KIN_GATE * res_scale
        heavy_k_thresh = TILE_HEAVY_KIN_THRESH * res_scale
        heavy_d_thresh = TILE_HEAVY_DISP_THRESH * res_scale
        heavy_rb_k_gate = TILE_HEAVY_RAW_BLEND_KIN_GATE * res_scale
        heavy_encode_cache: "OrderedDict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

        def get_heavy_encoded(fid: int, mask_sig: int, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            key = (fid, mask_sig)
            cached = heavy_encode_cache.get(key)
            if cached is not None:
                heavy_encode_cache.move_to_end(key)
                return cached
            heavy_encode_req.infer([frame])
            img_lo_pad = np.array(heavy_encode_req.get_output_tensor(0).data, copy=True)
            feat_pad = np.array(heavy_encode_req.get_output_tensor(1).data, copy=True)
            heavy_encode_cache[key] = (img_lo_pad, feat_pad)
            if len(heavy_encode_cache) > 6:
                heavy_encode_cache.popitem(last=False)
            return img_lo_pad, feat_pad

        post_q: "queue.Queue[Optional[Tuple[Any, ...]]]" = queue.Queue()

        def post_worker():
            try:
                while True:
                    item = post_q.get()
                    if item is None:
                        break
                    if stop_event.is_set():
                        continue
                    (
                        seq,
                        out_u8,
                        err_tiles,
                        fid0,
                        f0,
                        fid1,
                        f1,
                        frac,
                        f0_clean,
                        f1_clean,
                        m0_gpu,
                        m1_gpu,
                        prep0,
                        prep1,
                        same_sub,
                    ) = item
                    src_f = f0 if frac < 0.5 else f1

                    b_tiles = err_tiles[0, 0]
                    w_tiles = err_tiles[0, 1]
                    k_tiles = err_tiles[0, 2]
                    d_tiles = err_tiles[0, 3]
                    rb_top = err_tiles[0, 4, :sub_row_start, :]
                    k_top = k_tiles[:sub_row_start, :]
                    d_top = d_tiles[:sub_row_start, :]
                    is_extreme = bool((
                        ((b_tiles > TILE_EXTREME_BLEND_THRESH) & (k_tiles > ext_k_gate))
                        | ((w_tiles > TILE_EXTREME_WARP_THRESH) & (b_tiles > TILE_EXTREME_WARP_BLEND_GATE) & (k_tiles > ext_k_gate))
                        | ((k_tiles > ext_k_thresh) & (d_tiles > ext_d_thresh) & (b_tiles > TILE_EXTREME_KIN_BLEND_GATE))
                    ).any() or (
                        ((rb_top > ext_rb_thresh) & (k_top > ext_rb_k_gate))
                        | ((rb_top > ext_rb_disp_thresh) & (d_top > ext_rb_d_gate))
                    ).any())

                    if is_extreme:
                        final_buf: Any = memoryview(src_f).cast("B")
                        with stats_lock:
                            stats["extreme_bypasses"] += 1
                    else:
                        if tier1_is_heavy:
                            with stats_lock:
                                stats["heavy_frames"] += 1
                        elif heavy_req is not None:
                            is_heavy = bool((
                                ((b_tiles > TILE_HEAVY_BLEND_THRESH) & (k_tiles > heavy_k_gate))
                                | ((w_tiles > TILE_HEAVY_WARP_THRESH) & (b_tiles > TILE_HEAVY_WARP_BLEND_GATE) & (k_tiles > heavy_k_gate))
                                | ((k_tiles > heavy_k_thresh) & (d_tiles > heavy_d_thresh) & (b_tiles > TILE_HEAVY_KIN_BLEND_GATE))
                            ).any() or (
                                (rb_top > TILE_HEAVY_RAW_BLEND_THRESH) & (k_top > heavy_rb_k_gate)
                            ).any())
                            if is_heavy:
                                # Time-symmetric swap for frac > 0.5 avoids RIFE v4.25 t>0.5 asymmetry
                                if frac > 0.5:
                                    ts_h = np.array([[[[1.0 - frac]]]], dtype=np.float32)
                                    a_c, b_c = f1_clean, f0_clean
                                    ma_g, mb_g = m1_gpu, m0_gpu
                                    a_fid, b_fid = fid1, fid0
                                    a_sig = prep1.version if prep1 is not None else 0
                                    b_sig = prep0.version if prep0 is not None else 0
                                else:
                                    ts_h = np.array([[[[frac]]]], dtype=np.float32)
                                    a_c, b_c = f0_clean, f1_clean
                                    ma_g, mb_g = m0_gpu, m1_gpu
                                    a_fid, b_fid = fid0, fid1
                                    a_sig = prep0.version if prep0 is not None else 0
                                    b_sig = prep1.version if prep1 is not None else 0

                                if use_split_heavy and heavy_encode_req is not None:
                                    h_img0, h_feat0 = get_heavy_encoded(a_fid, a_sig, a_c)
                                    h_img1, h_feat1 = get_heavy_encoded(b_fid, b_sig, b_c)
                                    heavy_req.infer([a_c, b_c, h_img0, h_img1, h_feat0, h_feat1, ts_h, ma_g, mb_g])
                                else:
                                    heavy_req.infer([a_c, b_c, ts_h, ma_g, mb_g])
                                out_u8 = np.array(heavy_req.get_output_tensor(0).data, copy=True)
                                with stats_lock:
                                    stats["heavy_frames"] += 1

                        if prep0 is not None or prep1 is not None:
                            if composite_verified_sub_inplace(
                                out_u8, f0, f1, frac, prep0, prep1, same_sub
                            ):
                                with stats_lock:
                                    stats["sub_guards"] += 1

                        final_buf = memoryview(out_u8).cast("B")

                    with write_lock:
                        pending[seq] = final_buf
                        flush_ready_locked()
            except Exception as exc:
                sys.stderr.write(f"post_worker error: {exc}\n")
                stop_event.set()

        post_thread = threading.Thread(target=post_worker, daemon=True)
        post_thread.start()

        aiq = ov.AsyncInferQueue(compiled, 4)

        def on_infer_done(req, userdata):
            if stop_event.is_set():
                return
            (
                seq,
                fid0,
                f0,
                fid1,
                f1,
                frac,
                f0_clean,
                f1_clean,
                m0_gpu,
                m1_gpu,
                prep0,
                prep1,
                same_sub,
            ) = userdata[:13]
            out_u8 = np.array(req.get_output_tensor(0).data, copy=True)
            err_tiles = np.array(req.get_output_tensor(1).data, copy=True)
            post_q.put((
                seq,
                out_u8,
                err_tiles,
                fid0,
                f0,
                fid1,
                f1,
                frac,
                f0_clean,
                f1_clean,
                m0_gpu,
                m1_gpu,
                prep0,
                prep1,
                same_sub,
            ))

        aiq.set_callback(on_infer_done)

        def check_alive() -> bool:
            if stop_event.is_set():
                return False
            if mpv_proc is not None and mpv_proc.poll() is not None:
                mpv_closed_event.set()
                stop_event.set()
                return False
            if enc_proc.poll() is not None:
                stop_event.set()
                return False
            return True

        def wait_backpressure(cur_seq: int) -> bool:
            with write_lock:
                while cur_seq - next_write_seq >= 12:
                    if not check_alive():
                        return False
                    write_cond.wait(timeout=0.1)
            return check_alive()

        sub_tracker = SubtitleTracker(out_h, out_w, sub_y0, sub_y1, sub_x0, sub_x1)
        encode_cache: "OrderedDict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

        def get_encoded(fid: int, mask_sig: int, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            key = (fid, mask_sig)
            cached = encode_cache.get(key)
            if cached is not None:
                encode_cache.move_to_end(key)
                return cached
            encode_req.infer([frame])
            img_lo_pad = np.array(encode_req.get_output_tensor(0).data, copy=True)
            feat_pad = np.array(encode_req.get_output_tensor(1).data, copy=True)
            encode_cache[key] = (img_lo_pad, feat_pad)
            if len(encode_cache) > ENCODE_CACHE_MAX:
                encode_cache.popitem(last=False)
            return img_lo_pad, feat_pad

        def emit_copy(frame: np.ndarray) -> bool:
            nonlocal seq_counter
            if not wait_backpressure(seq_counter):
                return False
            seq = seq_counter
            seq_counter += 1
            mv = memoryview(frame).cast("B")
            with write_lock:
                pending[seq] = mv
                flush_ready_locked()
            return True

        def emit_rife(fid0: int, f0: np.ndarray, fid1: int, f1: np.ndarray, frac: float) -> bool:
            nonlocal seq_counter
            if not wait_backpressure(seq_counter):
                return False
            seq = seq_counter
            seq_counter += 1
            if args.no_sub_guard:
                f0_clean, m0_gpu, prep0 = f0, sub_tracker.zero_gpu_mask, None
                f1_clean, m1_gpu, prep1 = f1, sub_tracker.zero_gpu_mask, None
                same_sub = False
            else:
                use0, use1, same_sub = sub_tracker.verify_subtitle_pair(fid0, f0, fid1, f1)
                f0_clean, m0_gpu, prep0 = sub_tracker.get_prepared_sub(fid0, f0, use0)
                f1_clean, m1_gpu, prep1 = sub_tracker.get_prepared_sub(fid1, f1, use1)
            sig0 = prep0.version if prep0 is not None else 0
            sig1 = prep1.version if prep1 is not None else 0

            # Time-symmetric swap for frac > 0.5 keeps RIFE in its cleaner [0, 0.5] regime (0 extra GPU cost)
            if frac > 0.5:
                ts_arr = np.array([[[[1.0 - frac]]]], dtype=np.float32)
                a_clean, b_clean = f1_clean, f0_clean
                ma_gpu, mb_gpu = m1_gpu, m0_gpu
                a_fid, b_fid = fid1, fid0
                a_sig, b_sig = sig1, sig0
            else:
                ts_arr = np.array([[[[frac]]]], dtype=np.float32)
                a_clean, b_clean = f0_clean, f1_clean
                ma_gpu, mb_gpu = m0_gpu, m1_gpu
                a_fid, b_fid = fid0, fid1
                a_sig, b_sig = sig0, sig1

            if use_split_encode:
                img_a_lo, feat_a = get_encoded(a_fid, a_sig, a_clean)
                img_b_lo, feat_b = get_encoded(b_fid, b_sig, b_clean)
                aiq.start_async(
                    [a_clean, b_clean, img_a_lo, img_b_lo, feat_a, feat_b, ts_arr, ma_gpu, mb_gpu],
                    userdata=(
                        seq,
                        fid0,
                        f0,
                        fid1,
                        f1,
                        frac,
                        f0_clean,
                        f1_clean,
                        m0_gpu,
                        m1_gpu,
                        prep0,
                        prep1,
                        same_sub,
                        img_a_lo,
                        img_b_lo,
                        feat_a,
                        feat_b,
                        ts_arr,
                    ),
                )
            else:
                aiq.start_async(
                    [a_clean, b_clean, ts_arr, ma_gpu, mb_gpu],
                    userdata=(
                        seq,
                        fid0,
                        f0,
                        fid1,
                        f1,
                        frac,
                        f0_clean,
                        f1_clean,
                        m0_gpu,
                        m1_gpu,
                        prep0,
                        prep1,
                        same_sub,
                        ts_arr,
                    ),
                )
            return True

        eof_reached = False
        lookahead: "Deque[Tuple[int, np.ndarray]]" = deque()
        src_idx_cursor = 0
        raw_fid_counter = 0

        def pull_raw() -> Optional[Tuple[int, np.ndarray]]:
            nonlocal eof_reached, raw_fid_counter
            if lookahead:
                return lookahead.popleft()
            if eof_reached:
                return None
            while check_alive():
                try:
                    f = dec_q.get(timeout=0.2)
                    if f is None:
                        eof_reached = True
                        return None
                    fid = raw_fid_counter
                    raw_fid_counter += 1
                    return (fid, f)
                except queue.Empty:
                    continue
            return None

        def next_span():
            nonlocal src_idx_cursor
            item0 = pull_raw()
            if item0 is None:
                return None
            fid0, f0 = item0
            s_start = src_idx_cursor
            src_idx_cursor += 1
            span_len = 1
            while span_len < 4:
                item_n = pull_raw()
                if item_n is None:
                    return (s_start, src_idx_cursor, fid0, f0, -1, None, False)
                fid_n, fn = item_n
                mean_d, hot, hot25 = pair_metrics(f0, fn)
                if mean_d < DUP_MEAN_THRESH and hot < DUP_HOT_THRESH:
                    src_idx_cursor += 1
                    span_len += 1
                else:
                    # 6-gate monotonic fade-on-2s dedup: strictly span_len==1 -> 2, NEVER is_hold!
                    if span_len == 1 and DUP_MEAN_THRESH <= mean_d < 0.016 and hot25 < 0.002:
                        item2 = pull_raw()
                        if item2 is not None:
                            fid2, f2 = item2
                            m12, _, h25_12 = pair_metrics(fn, f2)
                            lookahead.appendleft(item2)
                            if is_monotonic_fade_dup(f0, fn, f2, mean_d, hot25, m12, h25_12):
                                src_idx_cursor += 1
                                return (s_start, src_idx_cursor, fid0, f0, fid2, f2, False)
                    lookahead.appendleft(item_n)
                    return (s_start, src_idx_cursor, fid0, f0, fid_n, fn, False)
            return (s_start, src_idx_cursor, fid0, f0, -1, None, True)

        ratio = src_fps / dst_fps
        out_m = 0
        t_loop_start = time.monotonic()
        last_status_t = t_loop_start
        dst_fps_float = float(dst_fps)
        speed_est = SpeedEstimator(t_loop_start, dst_fps_float)
        last_steady_speed = 0.0
        last_safe_speed = 0.0
        last_speed_ready = False

        span_q: "Deque[Tuple[Any, ...]]" = deque()
        span_eof = False

        def fill_span_q() -> None:
            nonlocal span_eof
            while not span_eof and len(span_q) < 3 and check_alive():
                sp = next_span()
                if sp is None:
                    span_eof = True
                    break
                if not args.no_sub_guard:
                    sub_tracker.observe(sp[2], sp[3])
                    if sp[5] is not None:
                        sub_tracker.observe(sp[4], sp[5])
                span_q.append(sp)

        while check_alive():
            fill_span_q()
            if not span_q:
                break
            span = span_q.popleft()
            fill_span_q()
            s_start, s_end, fid_cur, f_cur, fid_next, f_next, is_hold = span
            span_len = s_end - s_start
            is_cut = False
            if not is_hold and f_next is not None:
                c_mean, _, c_hot25 = pair_metrics(f_cur, f_next)
                is_cut = is_scene_cut(f_cur, f_next, c_mean, c_hot25)
                if is_cut:
                    with stats_lock:
                        stats["cut_spans"] += 1

            while check_alive():
                t_out_frac = out_m * ratio
                if t_out_frac >= s_end:
                    break
                frac = float(t_out_frac - s_start) / float(span_len)
                if is_hold or f_next is None:
                    ok = emit_copy(f_cur)
                elif is_cut:
                    with stats_lock:
                        stats["cut_bypasses"] += 1
                    ok = emit_copy(f_cur if t_out_frac < (s_end - fractions.Fraction(1, 2)) else f_next)
                elif frac < 0.05:
                    ok = emit_copy(f_cur)
                elif frac > 0.95:
                    ok = emit_copy(f_next)
                else:
                    with stats_lock:
                        stats["rife_frames"] += 1
                    ok = emit_rife(fid_cur, f_cur, fid_next, f_next, frac)
                if not ok:
                    break
                out_m += 1

                now = time.monotonic()
                if now - last_status_t >= 0.5:
                    vid_sec = out_m / dst_fps_float
                    with stats_lock:
                        hf = stats["heavy_frames"]
                        sg = stats["sub_guards"]
                        rf = stats["rife_frames"]
                    steady_speed, safe_speed, speed_ready = speed_est.update(now, vid_sec, rf)
                    last_steady_speed, last_safe_speed, last_speed_ready = (
                        steady_speed,
                        safe_speed,
                        speed_ready,
                    )
                    write_status_file(
                        status_file,
                        {
                            "res": f"{out_w}×{out_h}",
                            "fps_label": f"{target_int}fps",
                            "speed": steady_speed,
                            "speed_safe": safe_speed,
                            "speed_ready": speed_ready,
                            "rendered_sec": round(vid_sec, 1),
                            "remaining_sec": round(remaining_sec, 1),
                            "explicit_buf": explicit_buf,
                            "min_buf": min_buf,
                            "max_buf": max_buf,
                            "max_wait": max_wait,
                            "hybrid": hybrid_active,
                            "tier1": "heavy" if tier1_is_heavy else "lite",
                            "heavy_frames": hf,
                            "sub_guards": sg,
                            "eof": False,
                        },
                    )
                    last_status_t = now

        aiq.wait_all()
        post_q.put(None)
        post_thread.join(timeout=30.0)
        with write_lock:
            flush_ready_locked()
        enc_q.put(None)
        enc_thread.join(timeout=5.0)
        with stats_lock:
            hf_eof = stats["heavy_frames"]
            sg_eof = stats["sub_guards"]
        write_status_file(
            status_file,
            {
                "res": f"{out_w}×{out_h}",
                "fps_label": f"{target_int}fps",
                "speed": last_steady_speed,
                "speed_safe": last_safe_speed,
                "speed_ready": last_speed_ready,
                "rendered_sec": round(out_m / dst_fps_float, 1),
                "remaining_sec": round(remaining_sec, 1),
                "explicit_buf": explicit_buf,
                "min_buf": min_buf,
                "max_buf": max_buf,
                "max_wait": max_wait,
                "hybrid": hybrid_active,
                "tier1": "heavy" if tier1_is_heavy else "lite",
                "heavy_frames": hf_eof,
                "sub_guards": sg_eof,
                "eof": True,
            },
        )
        enc_rc: Optional[int] = None
        if not stop_event.is_set():
            enc_rc = enc_proc.wait(timeout=30.0)
        else:
            try:
                enc_rc = enc_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                enc_rc = enc_proc.poll()
        if enc_stderr_thread is not None:
            enc_stderr_thread.join(timeout=2.0)
        relay_init_done.wait(timeout=10.0)
        t_loop_end = time.monotonic()

        with enc_stderr_lock:
            stderr_snapshot = deque(enc_stderr_ring)

        if args.headless_out:
            out_bytes = (
                os.path.getsize(args.headless_out)
                if os.path.isfile(args.headless_out)
                else 0
            )
            vid_sec = out_m / dst_fps_float
            compile_s = t_compile_done - t_pipeline_start
            loop_s = max(0.001, t_loop_end - t_loop_start)
            wall_s = max(0.001, t_loop_end - t_pipeline_start)
            with stats_lock:
                st_snap = dict(stats)
            summary = {
                "target_fps": target_int,
                "device": device,
                "out_frames": out_m,
                "out_bytes": out_bytes,
                "enc_rc": enc_rc,
                "vid_sec": round(vid_sec, 3),
                "compile_s": round(compile_s, 3),
                "loop_s": round(loop_s, 3),
                "wall_s": round(wall_s, 3),
                "steady_rt": round(vid_sec / loop_s, 2),
                "wall_rt": round(vid_sec / wall_s, 2),
                "use_split_encode": use_split_encode,
                "vaapi_main10": use_vaapi_main10,
                "tier1_model": "heavy" if tier1_is_heavy else "lite",
                "heavy_enabled": hybrid_active,
                "sub_guard_enabled": not args.no_sub_guard,
                **st_snap,
            }
            sys.stderr.write("RIFE_HEADLESS_STATS=" + json.dumps(summary) + "\n")
            if not user_signal and (enc_rc != 0 or out_bytes <= 512):
                log_path = _save_encoder_error_log(
                    enc_argv, enc_rc, stderr_snapshot, detail=f"headless_out_bytes={out_bytes}"
                )
                last_err = stderr_snapshot[-1] if stderr_snapshot else "no stderr output"
                sys.stderr.write(
                    f"Encoder failed (rc={enc_rc}, bytes={out_bytes}): {last_err} (log: {log_path})\n"
                )
                return enc_rc if (enc_rc is not None and enc_rc != 0) else 1
        else:
            mpv_exited_after_ready = (
                handoff_ready
                and mpv_proc is not None
                and mpv_proc.poll() is not None
            )
            enc_failed = (
                not user_signal
                and not mpv_closed_event.is_set()
                and not mpv_exited_after_ready
                and (enc_rc not in (None, 0) or not handoff_ready)
            )
            if enc_failed:
                log_path = _save_encoder_error_log(
                    enc_argv,
                    enc_rc,
                    stderr_snapshot,
                    detail=f"enc_bytes_out={enc_bytes_out}, handoff_ready={handoff_ready}",
                )
                last_err = stderr_snapshot[-1] if stderr_snapshot else "encoder terminated unexpectedly"
                reason = f"Encoder failed (exit {enc_rc}): {last_err}"[:180]
                if not handoff_ready:
                    write_handoff(args.handoff_file, "error", reason)
                notify("AI RIFE — Encoder Error", f"{display_title}\n{reason}\nLog: {log_path}", nid)
                sys.stderr.write(f"{reason} (log: {log_path})\n")
                return enc_rc if (enc_rc is not None and enc_rc != 0) else 1

        if mpv_proc is not None:
            while mpv_proc.poll() is None and not stop_event.is_set():
                time.sleep(0.25)

        return 0
    except Exception as exc:
        if not handoff_ready:
            write_handoff(args.handoff_file, "error", str(exc))
        raise
    finally:
        stop_event.set()
        if sub_tracker is not None:
            sub_tracker.close()
        for fd in list(open_fds):
            safe_close_fd(fd)
        terminate_proc(dec_proc)
        terminate_proc(enc_proc)
        if mpv_proc is not None and mpv_proc.poll() is None:
            terminate_proc(mpv_proc)
        shutil.rmtree(workdir, ignore_errors=True)
