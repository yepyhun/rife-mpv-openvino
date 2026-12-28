"""CLI argument parsing and entry point for rife-anime-play."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from .pipeline import run_pipeline


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Native 1080p OpenVINO AI RIFE 2.1 Hybrid anime player for mpv")
    p.add_argument("--referrer", default=None, help="HTTP Referer header for direct streams or yt-dlp")
    p.add_argument("--user-agent", default=None, help="HTTP User-Agent header")
    p.add_argument("--title", default=None, help="Override media title displayed in mpv")
    p.add_argument("--start", type=float, default=None, help="Start playback at timestamp (seconds)")
    p.add_argument("--target-fps", type=int, default=40, help="Target interpolated frame rate (default: 40)")
    p.add_argument(
        "--buffer-secs",
        type=int,
        default=None,
        help="Fixed initial mpv pre-buffer in seconds (disables adaptive sizing)",
    )
    p.add_argument(
        "--max-buffer",
        type=int,
        default=240,
        help="Maximum adaptive pre-buffer in video seconds (default: 240)",
    )
    p.add_argument(
        "--max-wait",
        type=int,
        default=240,
        help="Maximum adaptive pre-buffer wall-clock wait in seconds (default: 240)",
    )
    p.add_argument("--device", default="GPU", help="OpenVINO device (default: GPU; e.g. GPU, GPU.0, CPU)")
    p.add_argument("--replace-pid", type=int, default=0, help="Close previous mpv PID once RIFE window opens")
    p.add_argument("--fullscreen", action="store_true", help="Open mpv in fullscreen mode")
    p.add_argument("--window-maximized", action="store_true", help="Open mpv maximized")
    p.add_argument("--ontop", action="store_true", help="Keep mpv window on top")
    p.add_argument("--geometry", default=None, help="Initial mpv window size/geometry (e.g. 1280x720)")
    p.add_argument("--handoff-file", default=None, help="Atomic JSON handoff status path for caller mpv")
    p.add_argument("--headless-out", default=None, help="Write MKV to file without opening mpv GUI")
    p.add_argument("--prewarm-only", action="store_true", help="Compile & cache OpenVINO models then exit")
    p.add_argument("--no-heavy", action="store_true", help="Disable Tier-2 RIFE heavy model fallback")
    p.add_argument(
        "--no-sub-guard",
        action="store_true",
        help="Disable hardsub Clean-Flow inpainting and GPU disocclusion un-ghosting",
    )
    p.add_argument("source", help="Local file path or HTTP/HTTPS media URL")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_pipeline(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
