# FrameCore

**A lightweight, hardware-aware video processing SDK and CLI for computer vision pipelines.**

[![CI](https://github.com/waybe123/FrameCore/actions/workflows/ci.yml/badge.svg)](https://github.com/waybe123/FrameCore/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

FrameCore provides streaming video decoding, VFR-accurate temporal sampling, shot boundary detection, dense/sparse optical flow motion analysis, heuristic quality assessment, perceptual & structural duplicate detection, black/freeze detection, memory-bounded batch processing, dataset export with leakage-free source-group splitting, and an optional worker-sharded PyTorch `IterableDataset`.

---

## Architecture

```mermaid
flowchart LR
    V["Video File (MP4/MOV/AVI/MKV/WEBM)"] --> SEC["Security & Bounds Validator"]
    SEC --> HW["Hardware Detector (CPU / RAM / NVDEC / VRAM)"]
    HW --> VR["VideoReader (PyAV / OpenCV / Optional CUDA NVDEC)"]
    VR --> TS["TemporalSampler (FPS / Interval / Uniform / Keyframe / Scene / Motion)"]
    TS --> PIPE["FramePipeline (Resize / Letterbox / Crop / Normalize / Filters)"]
    VR --> AN["Analyzers (SceneDetector / MotionAnalyzer / QualityAnalyzer / DuplicateDetector / FreezeDetector)"]
    PIPE --> OUT["DatasetExporter / BatchProcessor / PyTorch IterableDataset"]
    AN --> OUT
```

FrameCore processes frames via lazy generators and never loads entire video files into RAM. Hardware-accelerated video decoding (e.g. NVIDIA NVDEC via FFmpeg/PyAV) is tracked separately from GPU tensor inference (e.g. PyTorch CUDA).

---

## Installation

### Install directly from GitHub

```bash
pip install "git+https://github.com/waybe123/FrameCore.git@v1.0.0"
```

With optional PyTorch support:

```bash
pip install "framecore[torch] @ git+https://github.com/waybe123/FrameCore.git@v1.0.0"
```

### Local Development Setup

```bash
git clone https://github.com/waybe123/FrameCore.git
cd FrameCore
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,torch]"
```

See [docs/licensing.md](docs/licensing.md) for license details of underlying video backends (`av`, `opencv-python-headless`, FFmpeg).

---

## Python SDK Quickstart

### Chainable Frame Processing Pipeline

```python
from framecore import DatasetExporter, FramePipeline, VideoReader

with VideoReader("benchmarks/samples/flower.mp4", backend="auto", hwaccel="auto") as reader:
    pipeline = (
        FramePipeline(reader)
        .sample(fps=2.0)
        .resize(width=512)
        .filter_blur(min_sharpness=25.0)
        .deduplicate(method="dhash", threshold=0.95)
    )
    export_info = DatasetExporter.export_frames(pipeline, "output/flower_frames", image_format="jpg")
    print(export_info["frames_exported"], export_info["manifest_path"])
```

### Scene, Motion, Quality, Duplicate, and Freeze Analysis

```python
from framecore import (
    DuplicateDetector,
    FreezeDetector,
    MotionAnalyzer,
    QualityAnalyzer,
    SceneDetector,
    VideoReader,
)

with VideoReader("input.mp4") as reader:
    scenes = SceneDetector(method="histogram", threshold=0.35, min_scene_duration=0.5).detect(reader)
    motion = MotionAnalyzer(method="dense_flow").analyze(reader, sample_every_n=2)
    quality = QualityAnalyzer().analyze(reader, sample_every_n=5)
    duplicates = DuplicateDetector(method="ssim", similarity_threshold=0.99, window_size=30).detect(reader)
    freezes = FreezeDetector(min_freeze_duration=0.5).detect(reader)
```

### Letterbox Coordinate Mapping & Leakage-Free Splits

```python
from framecore import FramePipeline, VideoReader, source_group_split

with VideoReader("input.mp4") as reader:
    frames = FramePipeline(reader).sample(every_n=10).letterbox(640, 640).collect()
    lb = frames[0].metadata.letterbox
    mapped_box = lb.map_box(100, 50, 300, 250)
    original_box = lb.unmap_box(*mapped_box)

# Keep all frames from the same source_video_id inside the same split
splits = source_group_split(records, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
```

### Optional PyTorch Streaming DataLoader

```python
from framecore.pytorch import FrameCoreIterableDataset, create_dataloader

dataset = FrameCoreIterableDataset(
    ["clip_a.mp4", "clip_b.mkv"],
    fps=2.0,
    resize=(224, 224),
    normalize=True,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
)
loader = create_dataloader(dataset, batch_size=8, num_workers=2)
for tensors, meta in loader:
    ...
```

---

## CLI Usage

```bash
framecore --version
framecore inspect benchmarks/samples/flower.mp4 --format json
framecore extract benchmarks/samples/flower.mp4 -d out_frames --fps 2 --resize 512 --dedup
framecore scenes benchmarks/samples/flower.mp4 --method histogram --format csv -o scenes.csv
framecore motion benchmarks/samples/flower.mp4 --method dense_flow --every-n 5 --format json -o motion.json
framecore quality benchmarks/samples/flower.mp4 --every-n 5 --format csv -o quality.csv
framecore deduplicate benchmarks/samples/flower.mp4 --method ssim --threshold 0.98 --format json
framecore batch ./videos -d ./batch_out --workers 2 --fps 2.0 --timeout 120
framecore benchmark benchmarks/samples/flower.mp4 benchmarks/samples/flower.webm
```

---

## Verified Benchmark Results

Measured locally on **Windows 11 x64, Intel Core i7-12700H (14 cores / 20 logical CPUs), 16 GB RAM, NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB VRAM)** using `benchmarks/run_benchmarks.py` on a controlled 180-frame 640x360 synthetic ground-truth clip (`synthetic_gt.mp4`) and two CC0 960x540 real video clips (`flower.mp4` H.264, `flower.webm` VP8).

### 1. Synthetic Ground-Truth Detection Accuracy

| Task | Method | Precision | Recall | F1 | Notes |
| --- | --- | --- | --- | --- | --- |
| Shot Boundary Detection | `histogram` (`th=0.35`) | 0.8333 | 1.0000 | 0.9091 | `TP=5, FP=1, FN=0` (1 FP at synthetic +125 clipped exposure jump) |
| Duplicate Detection | `ssim` (`th=0.99`, `win=30`) | 1.0000 | 1.0000 | 1.0000 | `TP=28, FP=0, FN=0` |
| Duplicate Detection | `dhash` (`th=0.992`, `16x16`) | 0.2456 | 1.0000 | — | Coarse perceptual hash groups frames with small localized object motion |
| Black & Freeze Detection | `FreezeDetector` | — | — | — | Both black (`[70..79]`) & frozen (`[85..104]`) intervals detected |
| Blur Sharpness Separation | Laplacian variance | — | — | — | Sharp mean `15864.33` vs Gaussian blurred mean `17.19` |
| Brightness Shift | Mean luma | — | — | — | Before `79.62` vs After `200.13` |

### 2. Real Video Analysis (`flower.mp4` & `flower.webm`, CC0 960x540)

| Video | Codec | Duration | Scenes (`th=0.35`) | Quality Score (Mean) | Sharpness (Mean) | Dense Flow Mean |
| --- | --- | --- | --- | --- | --- | --- |
| `flower.mp4` | `h264` | 5.005s | 1 | 55.45 | 35.91 | 0.489 px/frame |
| `flower.webm` | `vp8` | 5.059s | 1 | 53.75 | 29.60 | 0.487 px/frame |

*(Note: Ground-truth annotations do not exist for the unlabelled CC0 flower clips, so no detection precision/recall is claimed on real videos.)*

### 3. Decoding & Pipeline Throughput

| Video | Backend / Mode | HW Accel Active | Throughput (FPS) | Process RSS (MB) | Notes |
| --- | --- | --- | --- | --- | --- |
| `synthetic_gt.mp4` (640x360) | `pyav` (CPU) | `False` | **2356.74** | 254.48 | 180 frames in 0.0764s |
| `synthetic_gt.mp4` (640x360) | `opencv` (CPU) | `False` | 1544.63 | 253.26 | 180 frames in 0.1165s |
| `synthetic_gt.mp4` (640x360) | `pyav` (`cuda` NVDEC) | `True` | 291.90 | 276.90 | Total GPU VRAM reported: 633.0 MiB |
| `flower.mp4` (960x540) | `pyav` (CPU) | `False` | **834.60** | 281.39 | 150 frames in 0.1797s |
| `flower.mp4` (960x540) | `opencv` (CPU) | `False` | 481.27 | 279.72 | 150 frames in 0.3117s |
| `flower.mp4` (960x540) | `pyav` (`cuda` NVDEC) | `True` | 231.97 | 282.89 | Total GPU VRAM reported: 654.0 MiB |
| `flower.webm` (960x540) | `pyav` (CPU) | `False` | **946.33** | 283.77 | 150 frames in 0.1585s |
| `flower.webm` (960x540) | `opencv` (CPU) | `False` | 507.89 | 283.61 | 150 frames in 0.2953s |
| `flower.webm` (960x540) | `pyav` (`cuda` NVDEC) | `True` | 230.62 | 285.69 | Total GPU VRAM reported: 644.0 MiB |
| `flower.mp4` (Pipeline) | `sample(every_n=2) -> resize(512) -> filter_blur -> dedup` | `False` | **83.05** sampled FPS | 281.16 | Peak Python alloc: 9.16 MiB |

*Note on NVDEC vs CPU on short clips:* On 5-second 540p clips, CUDA context creation and host-device frame transfer add ~0.5s overhead compared to multi-threaded CPU decoding on a 14-core CPU.

---

## Known Limitations

- **Hard Cuts vs Gradual Transitions**: `SceneDetector` targets abrupt shot boundaries (hard cuts). Slow gradual transitions (dissolves, fades, wipes) span many frames and are not guaranteed to be localized cleanly by pairwise frame metrics.
- **Optical Flow Units & Camera Motion**: `MotionAnalyzer` measures image-plane pixel displacement per frame pair (`px/frame`), not physical velocity. Optical flow magnitude alone cannot strictly separate camera ego-motion from foreground object motion.
- **Heuristic Quality Scores**: `QualityAnalyzer` computes deterministic computer vision heuristics (Laplacian variance, Sobel gradient, histogram entropy, Immerkaer noise). The composite `quality_score` is not a human-calibrated perceptual MOS score.
- **Static Camera vs Technical Freeze**: `FreezeDetector` cannot always distinguish a locked tripod shot of an unchanging scene from a technical video freeze using pixel values alone.
- **Seeking & Frame Indices**: When seeking directly by timestamp into compressed or VFR streams (`VideoReader.seek(t)`), `frame_index` is set to `None` unless seeking to `t=0`, because exact 0-based frame indices cannot be guaranteed without scanning from the start.
- **OpenCV Backend Limitations**: Keyframe (`is_keyframe`) detection and audio stream inspection require the default `pyav` backend.
