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
  │ Anime Cadence Analyzer (0.12 ms strided diff + <0.06 ms amortized)  │
  │   ├─ on-2s / on-3s duplicate dedup & 6-gate monotonic fade-on-2s    │
  │   └─ 2-stage flash-proof scene-cut bypass (affine gain + 10x16 NCC) │
  └──────────────────────────┬──────────────────────────────────────────┘
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Neural PP-OCRv5 Hardsub Engine + GPU Formula B                      │
  │   1. Async PP-OCRv5_mobile_det (CPU) + 5-frame temporal lookahead   │
  │   2. Phase-exact half-res sparse 4-dir IDW + 4-pass Jacobi plate    │
  │   3. Branch-validity-gated OpenVINO GPU Formula B disocclusion      │
  │   4. Ink-exact stroke/outline + Porter-Duff inverse alpha-matte AA  │
  └──────────────────────────┬──────────────────────────────────────────┘
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ OpenVINO GPU FP16 Hybrid Engine (Intel Arc Xe2)                     │
  │   ├─ Split & cached /encode (LRU) + 0.5x flow + time-symmetric swap │
  │   │    • <=720p: split rife_v4.25_heavy directly as Tier 1 (64-pad) │
  │   │    • >720p:  split rife_v4.25_lite Tier 1 + split heavy Tier 2  │
  │   └─ Post-check thread (5-ch 16x16->max GPU err_tiles, all rows):   │
  │        blend/warp_err (0.12 Weber), kin_err, disp_px, raw_blend_err │
  └──────────────────────────┬──────────────────────────────────────────┘
                             ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ FFmpeg hevc_vaapi (QP 15, BT.709, zero-B) + audio/sub mux ──► mpv   │
  │   • RAM-only /tmp demuxer cache + persistent zero-stutter rebuffer  │
  │   • Lightweight CAS-scaled.glsl + spline36 presentation on Wayland  │
  └─────────────────────────────────────────────────────────────────────┘
```

### 1. Single-Connection Streaming, VAAPI I/O, Adaptive Pre-Buffer, and Zero SSD Wear
Direct HTTP MP4/WebM URLs are streamed over a single FFmpeg VAAPI process that splits decoded RGB video frames and lossless copied audio/subtitle packets to separate pipes. An in-memory Python relay feeds audio and soft subtitles into the `hevc_vaapi` muxer without opening a second HTTP connection or blocking video flow. `mpv` buffers the resulting Matroska stream exclusively in `/tmp` (tmpfs) with zero SSD writes and full cleanup on exit.

During initial buffering and throughout playback, an asymmetric steady-state speed estimator (`speed` + dip-sensitive `speed_safe` + `eof` sentinel) feeds live telemetry to `rife-hud.lua`, which manages `cache-pause-wait` continuously with zero cliff discontinuities:
- **Fast AC / `>=1.25×` real-time:** settles to `min_buf` (`20 s` at 40 fps, `14 s` at 30 fps) for fast startup.
- **Borderline (`1.00×–1.25×`):** linearly ramps from `min_buf` up to a `35 s` safety knee (`30 s` on mid-playback rebuffers) to absorb GPU load dips without stalling.
- **Slower battery / shared-GPU (`<1.00×`):** scales target buffer to `ceil(rem_play * (1 - speed_safe) + knee)` using live remaining playback time (`remaining_sec - time-pos`), capped by `--max-buffer` (default `240 s`) and `--max-wait` (default `240 s`), displaying live `ETA` on OSD.
- **Persistent mid-playback rebuffer:** stays armed after startup (proactively updating `cache-pause-wait` and escalating margin after repeated underruns), cleanly releases `cache-pause-wait = 0` at `eof`, and binds `Space` for immediate start/resume *only* while paused for cache. Pass `--buffer-secs N` to lock a fixed initial buffer.

### 2. Split & Cached `/encode` (`lite` & `heavy`), Exact 0.5× Flow Scaling, and Time-Symmetric Swap
In anime animated on-2s or on-3s, each unique 24p drawing is referenced across multiple consecutive interpolated timestamps (`t = 0.3, 0.6, 0.9`, etc.) and again as `img0` on the next span. Optical flow runs at exact `0.5×` aspect-preserving resolution (`960×540` for 1080p, `640×360` for 720p) while warping native full-resolution frames. Both `rife_v4.25_lite.onnx` (128-px aligned) and `rife_v4.25_heavy.onnx` (64-px aligned, XMX-friendly `[192, 128, 96, 64, 32]` channels) are split at `/encode/cnn3/ConvTranspose` into two OpenVINO graphs:
- **Encoder graph (`LATENCY`, FP16):** computes padded low-res image + 4-channel feature map once per unique frame and stores them in an LRU cache.
- **Flow + Warp + Telemetry graph (`THROUGHPUT`, FP16, 4-stream `AsyncInferQueue`):** consumes the cached FP16 feature maps directly. On `<=720p` sources, split-`/encode` `rife_v4.25_heavy` runs directly as Tier 1 (eliminating moderate background/wall drag with ~2.8 ms delta vs. `lite`); on `>720p` sources, split `lite` runs as Tier 1 with split `heavy` as a ~3.5× faster Tier-2 fallback.
- **Time-symmetric input swap (`frac > 0.5`):** swaps `(img0, img1)` and evaluates `1 - frac` at zero extra GPU cost, keeping RIFE v4.25 inside its cleaner `[0, 0.5]` regime and reducing residual static-wall drift on late-span timestamps by 2.4–3.5×.

### 3. 5-Channel Dark-OLED Weber + Kinematic GPU `err_tiles` Routing
Rather than downloading full-resolution warp buffers to CPU for quality checks, the Tier-1 OpenVINO graph computes a 5-channel per-64×64-tile telemetry tensor (`[1, 5, tile_h, tile_w]` FP32, `16×16 avg_pool → 4×4 max_pool`, ~0.26 ms @ 720p / ~0.74 ms @ 1080p) directly on GPU:
- `ch0 = blend_err`, `ch1 = warp_err`: dark-OLED Weber normalization (`max(0, |w0 - w1| - 0.010) / max(0.12, lmax)`) excluding subtitle disocclusions.
- `ch2 = kin_err`: blend-weighted, 100% pan-invariant kinematic flow disagreement `||(1 - t)*f0 + t*f1||` in native output pixels (zero on clean static backgrounds and clean camera pans; spikes on occlusion tears and wall drag).
- `ch3 = disp_px`: blend-weighted implied local pixel displacement `||f1 - f0||` in native output pixels.
- `ch4 = raw_blend_err`: un-Weber-normalized `|w0 - w1| * blend_weight` (evaluated above the subtitle ROI) to catch bright-scene large-displacement limb/hair/eye teleports and smears without affecting smooth camera pans.

A dedicated post-check thread evaluates **all tile rows** with kinematic gating (so bright sparkles, pans, and smooth fades never false-trigger), bypassing extreme local discontinuities (e.g., off-screen limb teleports or 150 px drops) to the nearest crisp original frame and routing moderate 1080p occlusions to split Tier-2 `heavy`.

### 4. Neural PP-OCRv5 Hardsub Protection, Porter-Duff AA Compositing, and GPU Formula B
1. **Stage A — Async Neural Detector + 5-Frame Temporal Lookahead:** Runs OpenVINO CPU `PP-OCRv5_mobile_det` (`ppocrv5_mobile_det.onnx`, 4.6 MB, Apache-2.0) asynchronously on a tight letterbox-aware lower ROI with a 5-frame temporal lookahead window and content-verified subtitle swap/disappear tracking, eliminating background, face, and eye over-masking.
2. **Stage B — Phase-Exact Clean Plate:** Extracts an ink-exact stroke and true-color outline shell, requires clean anchor pixels outside the outline, fills masked pixels via sparse 4-directional `1/d²` IDW + 4-pass Jacobi diffusion, and writes strictly inside the full-res stroke + AA rim.
3. **Stage C — Branch-Validity-Gated GPU Formula B Disocclusion Blend:** Warps both half-res subtitle masks (`m0`, `m1`) using the exact same optical flow grid to obtain `wm0, wm1 ∈ [0, 1]` and gates each disocclusion push by branch validity (`v0 = clamp((mask - 0.05) * 6.67, 0, 1)`, `v1 = clamp((1 - mask - 0.05) * 6.67, 0, 1)`), preventing Formula B from selecting unconstrained near-zero-weight flow branches at small `t`:

```text
mask_eff = mask_src
         + (1 - mask_src) * wm1 * (1 - wm0) * v0
         - mask_src       * wm0 * (1 - wm1) * v1

out = w0 * mask_eff + w1 * (1 - mask_eff)
```

4. **Stage D — Ink-Exact Porter-Duff Inverse Alpha-Matte AA Compositing:** Extracts true foreground ink and outline colors inside the detected text boxes and solves continuous Porter-Duff inverse alpha-matte compositing along anti-aliased glyph and outline edges. This eliminates 6 Hz outline edge shimmer while letting moving hair and backgrounds glide cleanly underneath.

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

# 2. Download and SHA-256 verify RIFE v4.25 (AmusementClub vs-mlrt) and PP-OCRv5_mobile_det (4.6 MB, Apache-2.0) ONNX models
./scripts/download-models.sh
```

To install only the lightweight RIFE model alongside `ppocrv5_mobile_det.onnx` without Tier-2 heavy fallback, pass `./scripts/download-models.sh --lite-only`.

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
| `RIFE_MODEL_DIR` | `${XDG_DATA_HOME:-~/.local/share}/rife-openvino` | Directory containing `rife_v4.25_lite.onnx`, `rife_v4.25_heavy.onnx`, and `ppocrv5_mobile_det.onnx` |
| `RIFE_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/rife-openvino` | OpenVINO compiled GPU blob cache directory |
| `RIFE_VAAPI_DEV` | `/dev/dri/renderD128` | DRM render node for FFmpeg VA-API decode and `hevc_vaapi` encode |
| `RIFE_MPV_BIN` | `mpv` (from `PATH`) | Override `mpv` executable path |
| `RIFE_ANIME_PLAY_BIN` | `~/.local/bin/rife-anime-play` | Override launcher binary used by `shader-menu.lua` on `Alt+f` |

---

## Limitations

- **Linux + Intel OpenVINO GPU + VA-API target:** This pipeline is built and tested specifically for Intel integrated/discrete GPUs on Linux using OpenVINO GPU and VA-API (`hevc_vaapi`). NVIDIA and AMD users are better served by TensorRT / `vs-mlrt` or `rife-ncnn-vulkan`.
- **Extreme fast-action cuts cannot be invented by optical flow:** Discontinuous jumps (large unoccluded limb/weapon swings, smear frames, hard scene cuts) exceed what two-frame optical flow can reconstruct cleanly. `rife-anime-play` intentionally bypasses those frames with crisp originals (`cut_bypasses` / `extreme_bypasses`) rather than emitting warped artifacts.
- **Hardsub detector scope:** The neural `PP-OCRv5_mobile_det` hardsub engine targets burned-in dialogue subtitles (both outlined and outline-free) inside a tight letterbox-aware lower ROI while avoiding false positives on upper-frame artwork, faces, and stylized background signs.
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
- **Neural hardsub text detector (`PP-OCRv5_mobile_det`, Apache-2.0):** PaddlePaddle ([PaddlePaddle/PP-OCRv5_mobile_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx))
- **Inference & Playback Stack:** Intel OpenVINO, FFmpeg (VA-API), `mpv`
- **Optional third-party `mpv` shaders referenced in presets:** `CAS-scaled.glsl` (AMD FidelityFX CAS port), `CuNNy` (funnyplanter), `Anime4K` (bloc97)

Licensed under the [Mozilla Public License 2.0 (MPL-2.0)](LICENSE).
