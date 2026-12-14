# FrameCore Architecture & Algorithm Notes

## Streaming Pipeline Architecture

FrameCore is structured as a layered, memory-bounded video processing SDK:

1. **Security & Validation (`framecore.security`)**: Validates local file paths, rejects network/pipe protocols, enforces configurable byte size and frame dimension limits, and wraps external CLI probes (`nvidia-smi`) with `shell=False` and hard timeouts.
2. **Hardware Detection (`framecore.hardware`)**: Separates **video decoding acceleration** (FFmpeg/PyAV `cuda` NVDEC, `d3d11va`, `qsv`) from **tensor compute** (PyTorch CUDA / OpenCV CUDA). Neither capability is inferred from the other.
3. **Video Reader Engine (`framecore.reader`)**: Lazy generator-based decoding over PyAV (`av`) and OpenCV (`cv2`). Handles Variable Frame Rate (VFR) streams via per-frame presentation timestamps (`pts * time_base`) rather than assuming `index / nominal_fps`.
4. **Analyzers**:
   - `SceneDetector`: HSV histogram L1 distance, frame luminance difference, combined content difference, and rolling adaptive threshold. Designed for abrupt shot boundaries (hard cuts); gradual dissolves and fades are not guaranteed to trigger single-frame boundary peaks.
   - `MotionAnalyzer`: Frame difference, Farneback dense optical flow, and Lucas-Kanade sparse optical flow. Reports pixel displacement magnitudes (not physical velocity) and does not guarantee strict separation of camera ego-motion from foreground object motion.
   - `QualityAnalyzer`: Laplacian variance sharpness, Sobel gradient magnitude, histogram entropy, brightness/contrast, exposure ratios, HSV saturation, and Immerkaer noise variance. Composite scores are deterministic heuristics, not human-validated MOS scores.
   - `DuplicateDetector`: Exact SHA-256 hashing (hash-bucketed) and `dhash` / `phash` / `ssim` with bounded temporal sliding windows to avoid O(N^2) comparisons.
   - `FreezeDetector`: Luminance/dark-ratio black & near-black detection plus inter-frame difference freeze/static runs. Purely static locked-camera scenes cannot always be distinguished from technical encoder/decoder freezes using pixel values alone.
5. **Chainable Pipeline & Export (`framecore.pipeline`, `framecore.export`, `framecore.batch`, `framecore.pytorch`)**: Lazy iterators, aspect-preserving resize & letterbox coordinate mapping, bounded-queue batch processing with cancellation and fault isolation, leakage-free `source_group_split`, and worker-sharded PyTorch `IterableDataset`.
