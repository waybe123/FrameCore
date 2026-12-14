"""Temporal frame sampling strategies with VFR-aware timestamp selection."""

from __future__ import annotations

import random
from collections.abc import Iterator
from typing import Literal

from .exceptions import BackendUnavailableError
from .reader import VideoReader
from .types import Frame

SamplingMethod = Literal[
    "all",
    "every_n",
    "interval",
    "fps",
    "uniform",
    "random",
    "keyframe",
    "scene",
    "motion",
]


class TemporalSampler:
    """Lazy temporal frame sampler operating on a VideoReader."""

    def __init__(
        self,
        method: SamplingMethod = "all",
        *,
        every_n: int = 1,
        interval: float | None = None,
        fps: float | None = None,
        count: int | None = None,
        seed: int = 42,
        scene_threshold: float = 0.35,
        min_scene_duration: float = 0.5,
        motion_threshold: float = 2.0,
    ) -> None:
        self.method = method
        self.every_n = max(1, int(every_n))
        self.interval = interval
        self.fps = fps
        self.count = count
        self.seed = seed
        self.scene_threshold = scene_threshold
        self.min_scene_duration = min_scene_duration
        self.motion_threshold = motion_threshold

    def sample(self, reader: VideoReader) -> Iterator[Frame]:
        """Yield sampled frames from ``reader`` with sampling_method metadata set."""
        m = self.method
        if m == "all":
            for frame in reader.iter_frames():
                yield frame.copy(sampling_method="all")
            return

        if m == "every_n":
            step = self.every_n
            for idx, frame in enumerate(reader.iter_frames()):
                if idx % step == 0:
                    yield frame.copy(sampling_method=f"every_n:{step}")
            return

        if m in ("interval", "fps"):
            step_sec = self.interval if m == "interval" else (1.0 / self.fps if self.fps and self.fps > 0 else None)
            if step_sec is None or step_sec <= 0:
                raise ValueError(f"Positive interval/fps required for method='{m}'.")
            label = f"interval:{step_sec:.4f}s" if m == "interval" else f"fps:{self.fps}"
            next_target: float | None = None
            for frame in reader.iter_frames():
                ts = frame.timestamp
                if next_target is None:
                    next_target = ts + step_sec
                    yield frame.copy(sampling_method=label)
                elif ts + 1e-6 >= next_target:
                    # Advance target without drifting behind on VFR gaps
                    while next_target <= ts + 1e-6:
                        next_target += step_sec
                    yield frame.copy(sampling_method=label)
            return

        if m == "uniform":
            k = self.count if self.count is not None else 8
            if k <= 0:
                return
            meta = reader.metadata
            if meta.duration > 0:
                if k == 1:
                    targets = [0.0]
                else:
                    # Avoid seeking right past the final frame
                    max_t = max(0.0, meta.duration - 1e-3)
                    targets = [i * max_t / (k - 1) for i in range(k)]
                for t in targets:
                    fr = reader.seek(t)
                    if fr is not None:
                        yield fr.copy(sampling_method=f"uniform:{k}")
                return
            # Fallback when duration is unavailable: materialise indices only if small
            frames = list(reader.iter_frames())
            if not frames:
                return
            if k >= len(frames):
                for fr in frames:
                    yield fr.copy(sampling_method=f"uniform:{k}")
                return
            step = (len(frames) - 1) / (k - 1) if k > 1 else 0.0
            for i in range(k):
                idx = round(i * step)
                yield frames[idx].copy(sampling_method=f"uniform:{k}")
            return

        if m == "random":
            k = self.count if self.count is not None else 8
            if k <= 0:
                return
            rng = random.Random(self.seed)
            meta = reader.metadata
            if meta.duration > 0:
                max_t = max(0.0, meta.duration - 1e-3)
                targets = sorted(rng.uniform(0.0, max_t) for _ in range(k))
                for t in targets:
                    fr = reader.seek(t)
                    if fr is not None:
                        yield fr.copy(sampling_method=f"random:{k}")
                return
            frames = list(reader.iter_frames())
            if not frames:
                return
            chosen = sorted(rng.sample(range(len(frames)), min(k, len(frames))))
            for idx in chosen:
                yield frames[idx].copy(sampling_method=f"random:{k}")
            return

        if m == "keyframe":
            if reader.metadata.backend != "pyav":
                raise BackendUnavailableError(
                    "Keyframe sampling requires the 'pyav' backend to inspect I-frame flags."
                )
            for frame in reader.iter_frames():
                if frame.metadata.is_keyframe:
                    yield frame.copy(sampling_method="keyframe")
            return

        if m == "scene":
            from .scenes import SceneDetector

            detector = SceneDetector(
                threshold=self.scene_threshold,
                min_scene_duration=self.min_scene_duration,
            )
            scenes = detector.detect(reader, extract_representatives=True)
            for sc in scenes:
                if sc.representative_frame is not None:
                    yield sc.representative_frame.copy(sampling_method="scene")
            return

        if m == "motion":
            import cv2

            from ._cv_utils import frame_to_gray

            prev_gray = None
            for frame in reader.iter_frames():
                gray = frame_to_gray(frame)
                if prev_gray is None:
                    prev_gray = gray
                    yield frame.copy(sampling_method="motion")
                    continue
                diff = float(cv2.absdiff(prev_gray, gray).mean())
                prev_gray = gray
                if diff >= self.motion_threshold:
                    yield frame.copy(sampling_method="motion")
            return

        raise ValueError(f"Unsupported sampling method: {m}")
