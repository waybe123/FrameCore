"""Chainable, streaming frame processing pipeline API."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any, Literal

import cv2
import numpy as np

from ._cv_utils import frame_to_gray
from .duplicates import DuplicateMethod, compute_dhash, compute_exact_hash, compute_phash, hamming_similarity
from .motion import MotionAnalyzer, MotionMethod
from .quality import QualityAnalyzer, QualityThresholds
from .reader import ColorSpace, VideoReader
from .sampler import SamplingMethod, TemporalSampler
from .types import Frame, FrameMetadata, LetterboxInfo


class FramePipeline:
    """Lazy, chainable video frame processing pipeline.

    Example::

        reader = VideoReader("input.mp4")
        pipeline = (
            FramePipeline(reader)
            .sample(fps=2)
            .resize(width=512)
            .filter_blur(min_sharpness=50)
            .deduplicate()
        )
        for frame in pipeline:
            process(frame)
    """

    def __init__(
        self,
        source: VideoReader | Iterable[Frame],
        _steps: list[Callable[[Iterator[Frame]], Iterator[Frame]]] | None = None,
    ) -> None:
        self._source = source
        self._steps: list[Callable[[Iterator[Frame]], Iterator[Frame]]] = list(_steps) if _steps else []

    def _clone_with(self, step: Callable[[Iterator[Frame]], Iterator[Frame]]) -> FramePipeline:
        return FramePipeline(self._source, [*self._steps, step])

    def sample(
        self,
        method: SamplingMethod | None = None,
        *,
        fps: float | None = None,
        every_n: int | None = None,
        interval: float | None = None,
        count: int | None = None,
        seed: int = 42,
        scene_threshold: float = 0.35,
        min_scene_duration: float = 0.5,
        motion_threshold: float = 2.0,
    ) -> FramePipeline:
        """Apply temporal frame sampling."""
        resolved_method: SamplingMethod
        if method is not None:
            resolved_method = method
        elif fps is not None:
            resolved_method = "fps"
        elif interval is not None:
            resolved_method = "interval"
        elif every_n is not None:
            resolved_method = "every_n"
        elif count is not None:
            resolved_method = "uniform"
        else:
            resolved_method = "all"

        sampler = TemporalSampler(
            method=resolved_method,
            every_n=every_n or 1,
            interval=interval,
            fps=fps,
            count=count,
            seed=seed,
            scene_threshold=scene_threshold,
            min_scene_duration=min_scene_duration,
            motion_threshold=motion_threshold,
        )

        # If source is VideoReader and this is the first step, leverage reader directly (enables seeking)
        if isinstance(self._source, VideoReader) and not self._steps:
            reader = self._source

            def _reader_sampler(_it: Iterator[Frame]) -> Iterator[Frame]:
                return sampler.sample(reader)

            return self._clone_with(_reader_sampler)

        # Stream-only fallback for post-transform sampling
        def _stream_sampler(it: Iterator[Frame]) -> Iterator[Frame]:
            if resolved_method == "every_n":
                step = max(1, every_n or 1)
                for idx, fr in enumerate(it):
                    if idx % step == 0:
                        yield fr.copy(sampling_method=f"every_n:{step}")
                return
            if resolved_method in ("interval", "fps"):
                step_sec = interval if resolved_method == "interval" else (1.0 / fps if fps and fps > 0 else None)
                if step_sec is None or step_sec <= 0:
                    raise ValueError("Positive interval/fps required.")
                next_t: float | None = None
                for fr in it:
                    if next_t is None or fr.timestamp + 1e-6 >= next_t:
                        next_t = (fr.timestamp if next_t is None else next_t) + step_sec
                        while next_t <= fr.timestamp + 1e-6:
                            next_t += step_sec
                        yield fr.copy(sampling_method=resolved_method)
                return
            for fr in it:
                yield fr

        return self._clone_with(_stream_sampler)

    def resize(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        keep_aspect: bool = True,
        interpolation: int = cv2.INTER_AREA,
    ) -> FramePipeline:
        """Resize frames while preserving aspect ratio by default."""
        if width is None and height is None:
            raise ValueError("At least one of 'width' or 'height' must be specified.")
        if width is not None and width <= 0:
            raise ValueError("width must be positive.")
        if height is not None and height <= 0:
            raise ValueError("height must be positive.")

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                src_h, src_w = fr.data.shape[:2]
                if width is not None and height is not None:
                    if keep_aspect:
                        scale = min(width / src_w, height / src_h)
                        dst_w = max(1, int(round(src_w * scale)))
                        dst_h = max(1, int(round(src_h * scale)))
                    else:
                        dst_w, dst_h = int(width), int(height)
                elif width is not None:
                    scale = width / src_w
                    dst_w = int(width)
                    dst_h = max(1, int(round(src_h * scale)))
                else:
                    assert height is not None
                    scale = height / src_h
                    dst_h = int(height)
                    dst_w = max(1, int(round(src_w * scale)))

                if (dst_w, dst_h) == (src_w, src_h):
                    yield fr
                    continue
                resized = cv2.resize(fr.data, (dst_w, dst_h), interpolation=interpolation)
                yield fr.copy(data=resized, current_resolution=(dst_w, dst_h))

        return self._clone_with(_step)

    def letterbox(
        self,
        width: int,
        height: int,
        *,
        fill_color: tuple[int, int, int] = (0, 0, 0),
        interpolation: int = cv2.INTER_AREA,
    ) -> FramePipeline:
        """Resize with aspect ratio preserved and pad to exact (width, height), recording mapping info."""
        if width <= 0 or height <= 0:
            raise ValueError("Letterbox width and height must be positive.")

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                src_h, src_w = fr.data.shape[:2]
                scale = min(width / src_w, height / src_h)
                new_w = max(1, int(round(src_w * scale)))
                new_h = max(1, int(round(src_h * scale)))

                resized = (
                    cv2.resize(fr.data, (new_w, new_h), interpolation=interpolation)
                    if (new_w, new_h) != (src_w, src_h)
                    else fr.data
                )
                pad_w = width - new_w
                pad_h = height - new_h
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top

                border_val: Any = fill_color[0] if resized.ndim == 2 else fill_color
                padded = cv2.copyMakeBorder(
                    resized,
                    pad_top,
                    pad_bottom,
                    pad_left,
                    pad_right,
                    borderType=cv2.BORDER_CONSTANT,
                    value=border_val,
                )
                lb_info = LetterboxInfo(
                    scale=scale,
                    pad_left=pad_left,
                    pad_top=pad_top,
                    pad_right=pad_right,
                    pad_bottom=pad_bottom,
                    src_width=src_w,
                    src_height=src_h,
                    dst_width=width,
                    dst_height=height,
                )
                yield fr.copy(
                    data=padded,
                    current_resolution=(width, height),
                    letterbox=lb_info,
                )

        return self._clone_with(_step)

    def crop(self, x: int, y: int, width: int, height: int) -> FramePipeline:
        """Crop a fixed rectangular region [x:x+width, y:y+height] clamped to frame bounds."""
        if width <= 0 or height <= 0:
            raise ValueError("Crop width and height must be positive.")

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                h, w = fr.data.shape[:2]
                x0 = max(0, min(w - 1, int(x)))
                y0 = max(0, min(h - 1, int(y)))
                x1 = max(x0 + 1, min(w, x0 + int(width)))
                y1 = max(y0 + 1, min(h, y0 + int(height)))
                cropped = np.ascontiguousarray(fr.data[y0:y1, x0:x1])
                yield fr.copy(data=cropped, current_resolution=(cropped.shape[1], cropped.shape[0]))

        return self._clone_with(_step)

    def center_crop(self, width: int, height: int) -> FramePipeline:
        """Center-crop each frame to at most (width, height)."""
        if width <= 0 or height <= 0:
            raise ValueError("Center crop width and height must be positive.")

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                h, w = fr.data.shape[:2]
                cw = min(w, int(width))
                ch = min(h, int(height))
                x0 = (w - cw) // 2
                y0 = (h - ch) // 2
                cropped = np.ascontiguousarray(fr.data[y0 : y0 + ch, x0 : x0 + cw])
                yield fr.copy(data=cropped, current_resolution=(cw, ch))

        return self._clone_with(_step)

    def to_color(self, color_space: ColorSpace = "RGB") -> FramePipeline:
        """Convert frame color representation (RGB, BGR, or GRAY)."""

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                src_cs = fr.metadata.color_space
                if src_cs == color_space:
                    yield fr
                    continue
                arr = fr.data
                if src_cs == "RGB" and color_space == "BGR":
                    out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                elif src_cs == "BGR" and color_space == "RGB":
                    out = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                elif src_cs == "RGB" and color_space == "GRAY":
                    out = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                elif src_cs == "BGR" and color_space == "GRAY":
                    out = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
                elif src_cs == "GRAY" and color_space in ("RGB", "BGR"):
                    out = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                else:
                    raise ValueError(f"Unsupported color conversion: {src_cs} -> {color_space}")
                yield fr.copy(data=out, color_space=color_space)

        return self._clone_with(_step)

    def normalize(
        self,
        *,
        scale: float = 1.0 / 255.0,
        mean: tuple[float, ...] | None = None,
        std: tuple[float, ...] | None = None,
        dtype: Literal["float32", "float64"] = "float32",
    ) -> FramePipeline:
        """Scale and optionally z-score normalize pixel values."""
        np_dtype = np.float32 if dtype == "float32" else np.float64

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            mean_arr = np.asarray(mean, dtype=np_dtype) if mean is not None else None
            std_arr = np.asarray(std, dtype=np_dtype) if std is not None else None
            for fr in it:
                arr = fr.data.astype(np_dtype) * np_dtype(scale)
                if mean_arr is not None:
                    arr = arr - mean_arr
                if std_arr is not None:
                    arr = arr / std_arr
                yield fr.copy(data=arr)

        return self._clone_with(_step)

    def filter_blur(self, *, min_sharpness: float = 50.0) -> FramePipeline:
        """Filter out frames whose Laplacian variance sharpness falls below ``min_sharpness``."""
        return self.filter_quality(min_sharpness=min_sharpness)

    def filter_quality(
        self,
        *,
        min_sharpness: float | None = None,
        min_brightness: float | None = None,
        max_brightness: float | None = None,
        min_contrast: float | None = None,
        max_noise: float | None = None,
    ) -> FramePipeline:
        """Filter frames using deterministic heuristic quality indicators."""
        analyzer = QualityAnalyzer(
            QualityThresholds(min_sharpness=min_sharpness if min_sharpness is not None else 0.0)
        )

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                qm = analyzer.assess_frame(fr)
                if min_sharpness is not None and qm.sharpness < min_sharpness:
                    continue
                if min_brightness is not None and qm.brightness < min_brightness:
                    continue
                if max_brightness is not None and qm.brightness > max_brightness:
                    continue
                if min_contrast is not None and qm.contrast < min_contrast:
                    continue
                if max_noise is not None and qm.noise_estimate > max_noise:
                    continue
                yield fr

        return self._clone_with(_step)

    def filter_black(self, *, min_brightness: float = 12.0, max_dark_ratio: float = 0.95) -> FramePipeline:
        """Drop black or near-black frames."""

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                gray = frame_to_gray(fr)
                if float(np.mean(gray)) <= min_brightness and float(np.mean(gray <= 20)) >= max_dark_ratio:
                    continue
                yield fr

        return self._clone_with(_step)

    def filter_motion(
        self,
        *,
        min_motion: float | None = None,
        max_motion: float | None = None,
        method: MotionMethod = "frame_diff",
        keep_first: bool = True,
    ) -> FramePipeline:
        """Filter frames based on pairwise motion magnitude relative to the previous yielded frame."""
        analyzer = MotionAnalyzer(method=method)

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            prev_gray: np.ndarray | None = None
            for fr in it:
                curr_gray = analyzer._prepare_gray(fr)
                if prev_gray is None:
                    prev_gray = curr_gray
                    if keep_first:
                        yield fr
                    continue
                mean_m, *_ = analyzer.measure_pair(prev_gray, curr_gray)
                prev_gray = curr_gray
                if min_motion is not None and mean_m < min_motion:
                    continue
                if max_motion is not None and mean_m > max_motion:
                    continue
                yield fr

        return self._clone_with(_step)

    def deduplicate(
        self,
        *,
        method: DuplicateMethod = "dhash",
        threshold: float = 0.92,
        window_size: int = 60,
    ) -> FramePipeline:
        """Drop exact or near-duplicate frames within a temporal sliding window."""

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            seen_exact: set[str] = set()
            recent_hashes: list[int] = []
            for fr in it:
                if method == "exact":
                    sig = compute_exact_hash(fr)
                    if sig in seen_exact:
                        continue
                    seen_exact.add(sig)
                    yield fr
                elif method in ("dhash", "phash"):
                    h = compute_dhash(fr) if method == "dhash" else compute_phash(fr)
                    if any(hamming_similarity(h, prev_h) >= threshold for prev_h in recent_hashes):
                        continue
                    recent_hashes.append(h)
                    if len(recent_hashes) > window_size:
                        recent_hashes.pop(0)
                    yield fr
                else:
                    # SSIM streaming window
                    from skimage.metrics import structural_similarity as ssim

                    gray = frame_to_gray(fr)
                    gh, gw = gray.shape[:2]
                    if gw > 128:
                        gray = cv2.resize(gray, (128, max(16, int(round(gh * 128 / gw)))))
                    if not hasattr(_step, "_recent_ssim"):
                        _step._recent_ssim = []  # type: ignore[attr-defined]
                    buf: list[np.ndarray] = _step._recent_ssim  # type: ignore[attr-defined]
                    if any(float(ssim(gray, prev_g, data_range=255)) >= threshold for prev_g in buf if prev_g.shape == gray.shape):
                        continue
                    buf.append(gray)
                    if len(buf) > window_size:
                        buf.pop(0)
                    yield fr

        return self._clone_with(_step)

    def select(self, predicate: Callable[[Frame], bool]) -> FramePipeline:
        """Keep only frames for which ``predicate(frame)`` returns True."""

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for fr in it:
                if predicate(fr):
                    yield fr

        return self._clone_with(_step)

    def limit(self, count: int) -> FramePipeline:
        """Stop iteration after yielding at most ``count`` frames."""
        cap = max(0, int(count))

        def _step(it: Iterator[Frame]) -> Iterator[Frame]:
            for idx, fr in enumerate(it):
                if idx >= cap:
                    break
                yield fr

        return self._clone_with(_step)

    def __iter__(self) -> Iterator[Frame]:
        # If step 0 is a reader-backed sampler, pass empty iterator; otherwise iterate source.
        if isinstance(self._source, VideoReader) and self._steps:
            stream: Iterator[Frame] = iter(()) if hasattr(self._steps[0], "__name__") and self._steps[0].__name__ == "_reader_sampler" else self._source.iter_frames()
        elif isinstance(self._source, VideoReader):
            stream = self._source.iter_frames()
        else:
            stream = iter(self._source)

        for step in self._steps:
            stream = step(stream)
        return stream

    def batches(
        self,
        batch_size: int = 8,
        *,
        drop_last: bool = False,
        stack: bool = True,
    ) -> Iterator[tuple[np.ndarray, list[FrameMetadata]] | list[Frame]]:
        """Yield fixed-size frame batches lazily."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        buf: list[Frame] = []
        for fr in self:
            buf.append(fr)
            if len(buf) == batch_size:
                if stack:
                    yield np.stack([f.data for f in buf], axis=0), [f.metadata for f in buf]
                else:
                    yield buf
                buf = []
        if buf and not drop_last:
            if stack:
                yield np.stack([f.data for f in buf], axis=0), [f.metadata for f in buf]
            else:
                yield buf

    def collect(self, max_frames: int | None = None) -> list[Frame]:
        """Materialize pipeline frames into a list (optionally capped by ``max_frames``)."""
        if max_frames is not None:
            return list(self.limit(max_frames))
        return list(self)
