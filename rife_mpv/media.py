"""Media probing, stream resolution, cadence metrics, notifications, and process/IPC helpers."""

from __future__ import annotations

import argparse
import fractions
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import numpy as np

from .config import (
    CUT_MEAN_THRESH,
    DUP_MEAN_THRESH,
    FFPROBE_BIN,
    MPV_BIN,
    NOTIFY_BIN,
    YTDLP_BIN,
)


def notify(summary: str, body: str, replace_id: int = 0) -> int:
    if not NOTIFY_BIN or not os.path.isfile(NOTIFY_BIN):
        return replace_id
    argv = [NOTIFY_BIN, "-a", "RIFE OpenVINO", "-p"]
    if replace_id > 0:
        argv.extend(["-r", str(replace_id)])
    argv.extend(["--", summary, body])
    try:
        res = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
            text=True,
        )
        out = (res.stdout or "").strip()
        return int(out) if out.isdigit() else replace_id
    except Exception:
        return replace_id


def tmp_free_bytes() -> int:
    st = os.statvfs("/tmp")
    return st.f_bavail * st.f_frsize


def is_http_url(s: str) -> bool:
    low = s.lower()
    return low.startswith("http://") or low.startswith("https://")


def ffmpeg_http_input_flags(referrer: Optional[str], user_agent: Optional[str]) -> List[str]:
    flags = [
        "-multiple_requests", "0",
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_on_network_error", "1",
        "-reconnect_on_http_error", "4xx,5xx",
        "-reconnect_delay_max", "5",
    ]
    if referrer:
        flags.extend(["-headers", f"Referer: {referrer}\r\n"])
    if user_agent:
        flags.extend(["-user_agent", user_agent])
    return flags


def write_status_file(path: str, payload: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except Exception:
        pass


def write_handoff(path: Optional[str], state: str, reason: Optional[str] = None) -> None:
    if not path:
        return
    write_status_file(path, {"state": state, "pid": os.getpid(), "reason": reason or ""})


def mpv_window_args(args: argparse.Namespace) -> List[str]:
    """Build mpv window-state flags so FPS switches preserve fullscreen/maximized/size."""
    out: List[str] = []
    if getattr(args, "fullscreen", False):
        out.append("--fullscreen")
    elif getattr(args, "window_maximized", False):
        out.append("--window-maximized=yes")
    elif getattr(args, "geometry", None):
        geom = str(args.geometry).strip()
        if geom and all(c in "0123456789x+-" for c in geom) and "x" in geom and not geom.startswith("-"):
            out.append(f"--geometry={geom}")
            out.append(f"--autofit={geom}")
    if getattr(args, "ontop", False):
        out.append("--ontop")
    return out


def fallback_to_standard_mpv(args: argparse.Namespace, reason: Optional[str] = None) -> int:
    if args.handoff_file:
        write_handoff(args.handoff_file, "error", reason or "AI RIFE launch failed")
        if reason and not args.headless_out:
            notify("mpv (Native 24p)", reason)
        return 2
    if reason and not args.headless_out:
        notify("mpv (Native 24p)", reason)
    if args.headless_out:
        sys.stderr.write(f"Fallback triggered: {reason}\n")
        return 2
    argv = [MPV_BIN, "--force-window=immediate"]
    if args.referrer:
        argv.append(f"--referrer={args.referrer}")
    if args.user_agent:
        argv.append(f"--user-agent={args.user_agent}")
    if args.title:
        argv.append(f"--force-media-title={args.title}")
    if args.start is not None and args.start >= 3.0:
        argv.append(f"--start={args.start:.3f}")
    argv.extend(mpv_window_args(args))
    argv.extend(["--", args.source])
    os.execv(MPV_BIN, argv)
    return 0


def probe_http_direct(url: str, referrer: Optional[str], user_agent: Optional[str]) -> bool:
    """Quick 0-byte Range probe (stdlib urllib) to check progressive video streams."""
    path_low = urlsplit(url).path.lower()
    if path_low.endswith((".m3u8", ".mpd")):
        return False
    headers = {"Range": "bytes=0-0"}
    if referrer:
        headers["Referer"] = referrer
    if user_agent:
        headers["User-Agent"] = user_agent
    req = urllib.request.Request(url, headers=headers, method="GET")
    ctype = ""
    try:
        with urllib.request.urlopen(req, timeout=6) as resp:
            ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
    except urllib.error.HTTPError as exc:
        ctype = (exc.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() if exc.headers else ""
        if exc.code not in (200, 206, 416):
            return False
    except Exception:
        return False

    return (
        ctype.startswith("video/")
        or ctype == "application/octet-stream"
        or path_low.endswith((".mp4", ".webm", ".mkv", ".mov"))
    )


def resolve_ytdlp_to_ram(
    url: str,
    workdir: str,
    referrer: Optional[str],
    user_agent: Optional[str],
    title: str,
    nid: int,
    headless: bool,
) -> Tuple[Optional[str], int]:
    """Resolve/fetch HLS or webpage URLs via yt-dlp."""
    if not YTDLP_BIN or not os.path.isfile(YTDLP_BIN):
        return None, nid
    if not headless:
        nid = notify("AI RIFE — Preparing", f"{title}\nLoading stream (yt-dlp)...", nid)
    out_tpl = os.path.join(workdir, "src.%(ext)s")
    argv = [
        YTDLP_BIN, "--no-playlist", "--no-part",
        "-f", "bestvideo[height<=?1080]+bestaudio/best[height<=?1080]/best",
        "--merge-output-format", "mkv",
        "--concurrent-fragments", "8",
        "--max-filesize", "2200M",
        "-o", out_tpl,
    ]
    if referrer:
        argv.extend(["--referer", referrer])
    if user_agent:
        argv.extend(["--user-agent", user_agent])
    argv.extend(["--", url])
    res = subprocess.run(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
    )
    if res.returncode != 0:
        return None, nid
    for fn in os.listdir(workdir):
        if fn.startswith("src.") and os.path.getsize(os.path.join(workdir, fn)) > 4096:
            return os.path.join(workdir, fn), nid
    return None, nid


def probe_media(path: str, referrer: Optional[str] = None, user_agent: Optional[str] = None) -> Dict[str, Any]:
    argv = [FFPROBE_BIN, "-v", "error"]
    if is_http_url(path):
        if referrer:
            argv.extend(["-headers", f"Referer: {referrer}\r\n"])
        if user_agent:
            argv.extend(["-user_agent", user_agent])
    argv.extend([
        "-show_entries", "stream=codec_type,width,height,r_frame_rate,avg_frame_rate,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        "--", path,
    ])
    raw = subprocess.check_output(argv, stderr=subprocess.DEVNULL, text=True, timeout=15)
    info = json.loads(raw)
    streams = info.get("streams") or []
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    if not vstreams:
        raise RuntimeError("No video stream found")
    st = vstreams[0]
    w = int(st["width"])
    h = int(st["height"])
    has_aux = any(s.get("codec_type") in ("audio", "subtitle") for s in streams)

    def parse_rate(val: Optional[str]) -> Optional[fractions.Fraction]:
        if not val or val in ("0/0", "N/A"):
            return None
        try:
            f = fractions.Fraction(val)
            return f if f > 0 else None
        except Exception:
            return None

    fps = parse_rate(st.get("r_frame_rate")) or parse_rate(st.get("avg_frame_rate"))
    if fps is None or fps > 120 or fps < 5:
        fps = parse_rate(st.get("avg_frame_rate")) or fractions.Fraction(24000, 1001)

    dur = None
    for cand in (st.get("duration"), (info.get("format") or {}).get("duration")):
        if cand and cand != "N/A":
            try:
                dur = float(cand)
                break
            except ValueError:
                pass

    return {"width": w, "height": h, "fps": fps, "duration": dur, "has_aux": has_aux}


def pair_metrics(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """Zero-sort 12x12-strided (mean_diff, hot6_ratio, hot25_ratio) (~0.30ms)."""
    diff = np.abs(
        a[0, ::12, ::12, :].astype(np.int16) - b[0, ::12, ::12, :].astype(np.int16)
    )
    mean_d = float(diff.mean()) / 255.0
    if mean_d < DUP_MEAN_THRESH:
        return mean_d, float((diff > 6).mean()), 0.0
    if mean_d >= CUT_MEAN_THRESH:
        return mean_d, 1.0, 1.0
    return mean_d, 1.0, float((diff > 25).mean())


def terminate_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=1.5)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass


def safe_close_fd(fd: Optional[int]) -> None:
    if fd is not None and fd >= 0:
        try:
            os.close(fd)
        except OSError:
            pass
