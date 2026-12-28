# rife-mpv-openvino

Real-time RIFE v4.25 anime frame interpolation for `mpv` on Intel Arc / OpenVINO GPUs, with cached `/encode` reuse, 2-tier `rife_v4.25_lite` / `rife_v4.25_heavy` GPU tile routing, and hardsub GPU un-ghosting.

![Hardsub GPU un-ghosting comparison](assets/hardsub-unghost-comparison.png)

*Synthetic 1080p optical-flow benchmark (`t = 0.5`, 36 px/frame cel sweep, Intel Arc 140V FP16, `rife_v4.25_lite.onnx`): Clean-Flow inpainting + GPU Formula B disocclusion un-ghosting improves subtitle-ROI background PSNR from **22.34 dB → 28.28 dB (+5.94 dB)** and subtitle glyph PSNR from **6.38 dB → 27.23 dB (+20.84 dB)**. Reproduce locally with `python3 bench/synthetic_hardsub_demo.py`.*

---

## Why This Exists

- **OpenVINO GPU FP16 vs. generic Vulkan VFI on Intel Xe2:** `rife-ncnn-vulkan` does not expose cached single-frame encoder reuse or fused GPU error telemetry and under-utilizes Intel Xe2 FP16 throughput on Lunar Lake / Arc 140V iGPUs. Compiling `rife_v4.25_lite` and `rife_v4.25_heavy` directly through OpenVINO GPU into cached FP16 device blobs enables `~1.6–2.2 s` warm starts and full graph fusion (flow, warping, mask disocclusion, and tile error pooling in a single GPU submission).
- **Exact integer cadence on 120 Hz OLED panels:** Standard 24p anime repeats frames in a 5:5 cadence on 120 Hz displays, which makes slow camera pans visibly judder on sample-and-hold OLEDs. Interpolating to **40 fps (3:1 integer cadence)** or **30 fps (4:1 integer cadence)** locks cleanly to 120 Hz without the soap-opera artifacting or sustained 60 fps iGPU thermal throttling of thin-and-light laptops.
- **Hardcoded subtitle ghosting breaks naive optical-flow VFI:** Web-stream anime frequently burns static 2-line white-fill, dark-outline subtitles into the video frame. Standard optical flow mixes the static text with moving cel backgrounds behind it, dragging doubled ghost glyphs across the frame and corrupting flow vectors across the bottom 20% of the picture.

---

## Architecture

```text
  Local file / HTTP URL (single connection; yt-dlp fallback for HLS/web)
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ FFmpeg VAAPI Decoder (single process)                               │
  │   ├─ pipe:1  ──► 1080p RGB24 frames (CFR)                           │
  │   └─ pipe:fd ──► lossless audio + soft-sub Matroska relay (in-RAM)  │
  └──────────────────────────┬──────────────────────────────────────────┘
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Anime Cadence Analyzer (0.30 ms strided diff)                       │
  │   ├─ on-2s / on-3s duplicate deduplication & held-shot copy bypass  │
  │   └─ scene-cut / discontinuous-jump bypass (mean > 0.072 | hot >22%)│
  └──────────────────────────┬──────────────────────────────────────────┘
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 3-Stage Hardsub Protection (CPU ROI + GPU Formula B)                │
  │   1. Temporal-verified 2-line outlined-text detector (IoU >= 0.45)  │
  │   2. Quarter-res vertical-linear clean-flow inpainting (M_inpaint)  │
  │   3. OpenVINO GPU Formula B mask-warp disocclusion blend            │
  │   4. Outline-hugging glyph composite (M_comp, 3x3 feathered edge)   │
  └──────────────────────────┬──────────────────────────────────────────┘
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ OpenVINO GPU FP16 Hybrid Engine (Intel Arc Xe2)                     │
  │   ├─ Tier 1: Split & cached /encode (LRU) + 0.5x flow + err_tiles   │
  │   └─ Post-check thread (Weber-normalized 64x64 err_tiles, all rows):│
  │        • blend > 0.19 or (warp > 0.58 & blend > 0.05) ──► original  │
  │        • blend > 0.135 or (warp > 0.42 & blend > 0.04) ──► heavy GPU│
  └──────────────────────────┬──────────────────────────────────────────┘
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ FFmpeg hevc_vaapi (QP 21, zero-B-frame) + audio/sub mux ──► mpv     │
  │   • RAM-only /tmp demuxer cache (zero SSD wear, full seekback)      │
  │   • Lightweight CAS-scaled.glsl + spline36 presentation on Wayland  │
  └─────────────────────────────────────────────────────────────────────┘
```

### 1. Single-Connection Streaming, VAAPI I/O, Adaptive Pre-Buffer, and Zero SSD Wear
Direct HTTP MP4/WebM URLs are streamed over a single FFmpeg VAAPI process that splits decoded RGB video frames and lossless copied audio/subtitle packets to separate pipes. An in-memory Python relay feeds audio and soft subtitles into the `hevc_vaapi` muxer without opening a second HTTP connection or blocking video flow. `mpv` buffers the resulting Matroska stream exclusively in `/tmp` (tmpfs) with zero SSD writes and full cleanup on exit.

During initial buffering, a steady-state speed estimator feeds live render speed to `rife-hud.lua`, which dynamically adjusts `cache-pause-wait`:
- **Fast AC / >1.05× real-time:** settles to `min_buf` (`20 s` at 40 fps, `10 s` at 30 fps) for fast startup.
- **Slower battery / thermal-throttled (<1.05×):** scales target buffer to `ceil(remaining_sec * (1 - speed) + 15)`, capped by both `--max-buffer` (default `240 s` video) and `--max-wait` (default `240 s` wall-clock), displaying live `ETA` on OSD.
- **Override at any time:** press `Space` during pre-buffer to start playback immediately (normal `Space` pause/resume is restored automatically), or pass `--buffer-secs N` for a fixed buffer.

### 2. Split & Cached `/encode` and Exact 0.5× Flow Scaling
In anime animated on-2s or on-3s, each unique 24p drawing is referenced across multiple consecutive interpolated timestamps (`t = 0.3, 0.6, 0.9`, etc.) and again as `img0` on the next span. Optical flow runs at exact `0.5×` aspect-preserving resolution (`960×540` for 1080p, `640×360` for 720p — ~2.9× faster at 720p while warping native full-resolution frames). At model-build time, `rife-anime-play` splits `rife_v4.25_lite.onnx` at `/encode/cnn3/ConvTranspose` into two OpenVINO graphs:
- **Encoder graph (`LATENCY`, FP16):** computes padded low-res image + 4-channel feature map once per unique frame and stores them in an 8-entry LRU cache.
- **Flow + Warp + Telemetry graph (`THROUGHPUT`, FP16, 4-stream `AsyncInferQueue`):** consumes the cached FP16 feature maps directly, eliminating redundant `/encode` passes across multi-frame spans.

### 3. Per-Pixel Weber-Normalized, All-Row Subtitle-Clean GPU 64×64 `err_tiles` Routing
Rather than downloading full-resolution warp buffers to CPU for quality checks, the Tier-1 OpenVINO graph computes FP16-safe per-pixel Weber-normalized warp error directly on GPU (`raw_diff * (1 - wm0) * (1 - wm1) / max(0.25, mean_c(max(w0, w1)))`), excluding both disocclusion seams and inpainted subtitle interiors, then pools `(blend_err, warp_err)` via two `8×8` average-pool stages into a 4 KB FP32 tile grid (`[1, 2, 17, 30]` at 1080p). A dedicated post-check thread evaluates **all tile rows** without stalling the `AsyncInferQueue`:
- `max_blend > 0.19` or any tile with `(warp > 0.58 and blend > 0.05)`: extreme local disocclusion/smear (including dark scenes and lower-frame limbs behind subtitles) — bypasses interpolation and emits the nearest crisp original frame.
- `max_blend > 0.135` or any tile with `(warp > 0.42 and blend > 0.04)`: moderate occlusion (e.g., fast hands or hair) — re-renders that frame on GPU with Tier-2 `rife_v4.25_heavy.onnx`.

### 4. Hardsub Protection and GPU Formula B Disocclusion Un-Ghosting
1. **Stage A — Zero-False-Positive Detector:** Scans the lower ROI (`y = 70%..99%`) with a `0.03 ms` quarter-res early exit, filters out large bright surfaces (sky, clothing, snow) via morphological erosion, requires double-sided horizontal or vertical dark outline bracketing around thin white strokes, enforces horizontal text-run structure, and verifies pairwise temporal stability across `(f0, f1)` (`IoU >= 0.45` or overlap `>= 0.60`).
2. **Stage B — Quarter-Res Vertical-Linear Clean-Flow Inpainting:** Builds an inpainting mask `M_inpaint` covering glyphs, outlines, and drop shadows, marks only strictly unmasked `2×2` quarter-res cells as valid (preventing outline color bleed), and fills masked spans via vertical linear interpolation with a 1-pass `[0.25, 0.5, 0.25]` horizontal smooth. Feeding `(f0_clean, f1_clean)` to RIFE recovers uncorrupted optical flow behind the static text.
3. **Stage C — Branchless FP16-Safe GPU Formula B Disocclusion Blend:** Even with clean optical flow, pixels warped from behind the subtitle footprint in one source frame (`wm0` or `wm1`) still contain inpainted fill while the other source frame holds the true unoccluded background. The OpenVINO graph warps both half-res subtitle masks (`m0`, `m1`) using the exact same normalized optical flow grid to obtain `wm0, wm1 ∈ [0, 1]` and computes the effective blend mask without branches or division-by-zero risks in FP16:

```text
mask_eff = mask_src
         + (1 - mask_src) * wm1 * (1 - wm0)
         - mask_src       * wm0 * (1 - wm1)

out = w0 * mask_eff + w1 * (1 - mask_eff)
```

When `wm1 = 1` and `wm0 = 0`, `mask_eff` shifts smoothly to `1.0` (selecting the true unoccluded background from `w0`); when `wm0 = 1` and `wm1 = 0`, `mask_eff` shifts to `0.0` (selecting `w1`); outside the subtitle footprint (`wm0 = wm1 = 0`), `mask_eff = mask_src` identically. Finally, Stage D restores untouched crisp subtitle glyphs from the nearest source frame using an outline-hugging composite mask (`M_comp`) with a `3×3` feathered edge.

---

## Benchmarks

Measured on **Intel Core Ultra 9 288V (Lunar Lake) / Intel Arc 140V Xe2 iGPU**:
- **OS / Kernel:** Linux `7.4.0-6-cachyos` (Wayland, AC power, `performance` profile)
- **Software:** OpenVINO `2026.5.1` (Intel OpenCL GPU runtime, `FP16`), Python 3, NumPy `2.5.5`, Pillow `13.0.0`, FFmpeg (`vaapi` / `hevc_vaapi`)
- **Resolution:** Native `1920×1080` RGB output with `960×540` (0.5×) optical flow

### OpenVINO GPU Kernel & Pipeline Timings (1080p, FP16)

| Stage / Workload | Configuration | Measured Latency / Time | Effective Rate |
|---|---|---:|---:|
| Warm-cache GPU compile (`rife-anime-play`) | Split `lite` + `heavy` blobs | `1.58 – 2.14 s` | startup only |
| Warm-cache GPU compile (standalone bench) | Single `rife_v4.25_lite` Formula B | `0.58 s` | startup only |
| Split `/encode` (`rife_v4.25_lite`) | `LATENCY`, FP16 (cached per unique 24p frame) | `8.14 ms` | `122.9` enc/s |
| Split `flow + warp + Formula B + err_tiles` | `LATENCY` / `THROUGHPUT` (4 streams), FP16 | `61.5 – 64.2 ms` | `15.6 – 16.3` interp fps |
| Unsplit `rife_v4.25_lite + err_tiles` | `THROUGHPUT` (4 streams), FP16 | `68.5 ms` | `14.6` interp fps |
| Tier-2 `rife_v4.25_heavy` fallback | `LATENCY`, FP16 (triggered on flagged tiles only) | `59.1 ms` | `16.9` interp fps |
| Hardsub detector + clean-flow inpainting | CPU ROI (`y=70%..99%`), cached per unique frame | `7.2 – 12.1 ms` / frame | per unique frame |
| Outline-hugging glyph composite | CPU ROI, feathered `3×3` | `3.7 – 5.7 ms` | per guarded frame |

### End-to-End Headless Pipeline (`VAAPI decode → RIFE + Hardsub Guard → hevc_vaapi`)

| Synthetic 1080p 24p (on-2s) Workload | Target FPS | Warm Compile | Steady-State Speed | Notes |
|---|---:|---:|---:|---|
| Mixed motion + scene-cut cadence (hardsubs active) | `40 fps` | `1.89 s` | `1.15×` RT | Sustained real-time |
| Mixed motion + scene-cut cadence (hardsubs active) | `30 fps` | `1.58 s` | `1.61×` RT | Sustained real-time |
| Worst-case 100% continuous pan, zero holds, 100% hardsubs | `40 fps` | `2.14 s` | `0.43×` RT | Absorbed by `45 s` pre-buffer |
| Worst-case 100% continuous pan, zero holds, 100% hardsubs | `30 fps` | `2.56 s` | `0.57×` RT | Absorbed by `15 s` pre-buffer |

### Synthetic Hardsub Un-Ghosting Quality (`bench/synthetic_hardsub_demo.py`, 1080p, `t = 0.5`, 36 px/frame sweep)

| Metric (vs. Exact Analytic Ground Truth) | Before (Raw `rife_v4.25_lite`) | After (Clean-Flow + Formula B) | Delta |
|---|---:|---:|---:|
| Subtitle-ROI background PSNR (excluding glyphs) | `22.34 dB` | `28.28 dB` | **`+5.94 dB`** |
| Full-frame background PSNR (excluding glyphs) | `28.81 dB` | `31.26 dB` | **`+2.46 dB`** |
| Subtitle glyph PSNR (static 2-line hardsub) | `6.38 dB` | `27.23 dB` | **`+20.84 dB`** |

---

## Requirements & Installation

### System Dependencies (Linux)
- **Required:**
  - Intel GPU with OpenVINO GPU runtime (`intel-compute-runtime` / Level Zero / OpenCL) and VA-API (`intel-media-driver`)
  - Python `3.10+` with `openvino`, `numpy`, `Pillow`
  - `ffmpeg` and `ffprobe` built with VA-API (`hevc_vaapi`)
  - `mpv` (Wayland / `gpu-next` + Vulkan recommended)
  - `7z` (`7zip` / `p7zip`) or `bsdtar` (`libarchive`) and `curl` or `wget` for model download
- **Optional:**
  - `yt-dlp` (HLS / webpage stream fallback)
  - `notify-send` (`libnotify`, desktop status notifications)
  - Optional mpv GLSL shaders in `~/.config/mpv/shaders/` (e.g., `CAS-scaled.glsl`, `CuNNy-fast-SOFT-Q.glsl`, `Anime4K_Restore_CNN_M.glsl`)

### Quick Start

```bash
git clone https://github.com/yepyhun/rife-mpv-openvino.git
cd rife-mpv-openvino

# 1. Install CLI, rife_mpv package, and mpv scripts into XDG user directories
#    (~/.local/bin, ~/.local/share/rife-openvino, ~/.config/mpv/scripts)
./scripts/install.sh

# Optional alternative (Python packaging): install CLI & rife_mpv into a venv/site-packages
# pip install .

# 2. Download and SHA-256 verify official AmusementClub vs-mlrt RIFE v4.25 ONNX models
./scripts/download-models.sh
```

To install only the lightweight model without Tier-2 heavy fallback, pass `./scripts/download-models.sh --lite-only`.

Add the keybindings from [mpv/input.conf.example](mpv/input.conf.example) to `~/.config/mpv/input.conf` (the installer never modifies your existing `mpv.conf` or `input.conf`):

```conf
k script-binding shader_menu/open
Shift+k script-binding shader_menu/cycle
Alt+f script-binding shader_menu/rife_toggle
```

See [mpv/mpv.conf.example](mpv/mpv.conf.example) for a minimal `gpu-next` + Vulkan + VA-API configuration.

---

## Usage & mpv Integration

### CLI Examples

```bash
# Default 40 fps (3:1 cadence on 120 Hz displays) with hybrid heavy fallback and hardsub guard
rife-anime-play --target-fps=40 episode.mkv

# Lower GPU load / faster startup buffer: 30 fps (4:1 cadence on 120 Hz displays)
rife-anime-play --target-fps=30 episode.mkv

# Pre-compile and cache OpenVINO GPU blobs ahead of time (then exit)
rife-anime-play --prewarm-only episode.mkv

# Disable Tier-2 heavy model fallback or disable hardsub protection
rife-anime-play --no-heavy episode.mkv
rife-anime-play --no-sub-guard episode.mkv

# Headless offline encode to Matroska (emits RIFE_HEADLESS_STATS JSON on stderr)
rife-anime-play --target-fps=40 --headless-out interpolated.mkv episode.mkv

# Select a specific OpenVINO device (default: GPU)
rife-anime-play --device=GPU.0 episode.mkv

# Tune adaptive pre-buffer caps, or lock a fixed pre-buffer
rife-anime-play --max-buffer=180 --max-wait=180 episode.mkv
rife-anime-play --buffer-secs=20 episode.mkv
```

### Live `mpv` Hotkeys
- `Space` (during initial pre-buffer) — Start playback immediately without waiting for the full adaptive target; automatically restores normal `Space` pause/resume once playback begins.
- `k` — Open interactive OSD menu (switch shader presets or toggle OpenVINO RIFE mode).
- `Shift+k` — Cycle GLSL shader presets (`CuNNy Fast`, `CAS Sharp`, `Anime4K Restore M`, `Shaders OFF`). Missing shader files are skipped safely.
- `Alt+f` — Live handoff cycle **`40 fps → 30 fps → native 24p`** directly from the current playback timestamp (closes the previous window once the new pipeline opens).

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `RIFE_MODEL_DIR` | `${XDG_DATA_HOME:-~/.local/share}/rife-openvino` | Directory containing `rife_v4.25_lite.onnx` and `rife_v4.25_heavy.onnx` |
| `RIFE_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/rife-openvino` | OpenVINO compiled GPU blob cache directory |
| `RIFE_VAAPI_DEV` | `/dev/dri/renderD128` | DRM render node for FFmpeg VA-API decode and `hevc_vaapi` encode |
| `RIFE_MPV_BIN` | `mpv` (from `PATH`) | Override `mpv` executable path |
| `RIFE_ANIME_PLAY_BIN` | `~/.local/bin/rife-anime-play` | Override launcher binary used by `shader-menu.lua` on `Alt+f` |

---

## Limitations

- **Linux + Intel OpenVINO GPU + VA-API target:** This pipeline is built and tested specifically for Intel integrated/discrete GPUs on Linux using OpenVINO GPU and VA-API (`hevc_vaapi`). NVIDIA and AMD users are better served by TensorRT / `vs-mlrt` or `rife-ncnn-vulkan`.
- **Extreme fast-action cuts cannot be invented by optical flow:** Discontinuous jumps (large unoccluded limb/weapon swings, smear frames, hard scene cuts) exceed what two-frame optical flow can reconstruct cleanly. `rife-anime-play` intentionally bypasses those frames with crisp originals (`cut_bypasses` / `extreme_bypasses`) rather than emitting warped artifacts.
- **Hardsub detector scope:** The 3-stage detector targets standard high-contrast light-fill + dark-outline fansubs in the lower 30% of the frame. Translucent, gradient-filled, or unoutlined stylized typesetting/signs are intentionally ignored to avoid false positives on bright anime artwork.
- **Shader pairing on low-bitrate streams:** During active RIFE playback, keep post-processing lightweight (`CAS-scaled.glsl` + `spline36`, ~0.5 ms GPU) rather than stacking heavy neural restoration shaders that compete for the same iGPU memory bandwidth and power budget.

---

## Reproducing the Benchmark

Generate the deterministic 1920×1080 cel-shaded test pair, run both raw `rife_v4.25_lite` and the full 3-stage Clean-Flow + Formula B GPU pipeline on your OpenVINO device, print exact background/glyph PSNR deltas, and regenerate `assets/hardsub-unghost-comparison.png`:

```bash
python3 bench/synthetic_hardsub_demo.py
```

Optional flags: `--model /path/to/rife_v4.25_lite.onnx`, `--device GPU`, `--shift-px -36`, `--out path/to/output.png`.

---

## Repository Layout

```text
bin/rife-anime-play            Thin CLI launcher (auto-discovers repo, XDG, or site-packages)
rife_mpv/                      Core Python package (config, subtitle, models, media, pipeline, cli)
mpv/scripts/                   rife-hud.lua (OSD buffer/speed HUD) & shader-menu.lua (Alt+f / k)
scripts/                       install.sh, uninstall.sh, download-models.sh (SHA-256 verified)
bench/synthetic_hardsub_demo.py Reproducible 1080p hardsub un-ghosting benchmark & visual diff
pyproject.toml                 PEP 621 package metadata & rife-anime-play entry point
```

---

## Credits & License

- **RIFE (Real-Time Intermediate Flow Estimation):** Megvii Research / Zhewei Huang et al. ([hzwer/ECCV2022-RIFE](https://github.com/hzwer/ECCV2022-RIFE))
- **Pre-exported ONNX weights (`rife_v4.25_lite`, `rife_v4.25_heavy`):** AmusementClub ([AmusementClub/vs-mlrt](https://github.com/AmusementClub/vs-mlrt))
- **Inference & Playback Stack:** Intel OpenVINO, FFmpeg (VA-API), `mpv`
- **Optional third-party `mpv` shaders referenced in presets:** `CAS-scaled.glsl` (AMD FidelityFX CAS port), `CuNNy` (funnyplanter), `Anime4K` (bloc97)

Licensed under the [Mozilla Public License 2.0 (MPL-2.0)](LICENSE).
