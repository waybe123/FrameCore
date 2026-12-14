# Changelog

All notable changes to FrameCore will be documented in this file.

## [1.0.0] - 2026-12-14

### Added
- `VideoReader` streaming decoder supporting MP4, MOV, AVI, MKV, and WEBM via PyAV and OpenCV backends with VFR-safe PTS timestamping, timestamp seeking, audio stream metadata, and optional NVIDIA NVDEC (`cuda`) / D3D11VA / QSV hardware acceleration.
- `TemporalSampler` supporting `all`, `every_n`, `interval`, `fps`, `uniform`, `random`, `keyframe`, `scene`, and `motion` sampling strategies with full frame provenance metadata.
- `SceneDetector` with `histogram`, `frame_diff`, `content`, and `adaptive` shot boundary detection.
- `MotionAnalyzer` with `frame_diff`, Farneback `dense_flow`, and Lucas-Kanade `sparse_flow`, motion distribution histograms, and low/high-motion intervals.
- `QualityAnalyzer` with Laplacian variance sharpness, Sobel gradient magnitude, Shannon entropy, exposure indicators, saturation, and Immerkaer noise estimation.
- `DuplicateDetector` with `exact` (SHA-256), `dhash`, `phash`, and `ssim` using temporal windowing and hash bucketing.
- `FreezeDetector` for black, near-black, frozen, and long static intervals.
- `FramePipeline` chainable streaming API (`sample`, `resize`, `letterbox` with coordinate mapping, `crop`, `center_crop`, `to_color`, `normalize`, `filter_blur`, `filter_quality`, `filter_black`, `filter_motion`, `deduplicate`, `batches`, `collect`).
- `HardwareCapabilities` / `detect_hardware()` cleanly separating hardware video decoding from GPU tensor compute.
- `BatchProcessor` with directory scanning, bounded queues, progress callbacks, `CancellationToken`, timeouts, and fault isolation.
- `DatasetExporter` (JPEG/PNG frames, CSV manifest, JSON/CSV analysis reports) and leakage-free `source_group_split`.
- Optional `framecore.pytorch` (`FrameCoreIterableDataset` with worker-aware video sharding and `create_dataloader`).
- `framecore` CLI (`inspect`, `extract`, `scenes`, `motion`, `quality`, `deduplicate`, `batch`, `benchmark`, `--version`).
- Synthetic ground-truth and real CC0 video benchmark suite.
