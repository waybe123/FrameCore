"""Frame-to-frame motion analysis and optical flow estimators.

Note: Optical flow outputs represent image-plane pixel displacement per frame pair,
NOT physical velocity in world units. Global camera motion and independent object
motion are not strictly separated by optical flow magnitude alone.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import cv2
import numpy as np

from ._cv_utils import frame_to_gray
from .reader import VideoReader
from .types import Frame, FrameMotion, MotionInterval, MotionStats

MotionMethod = Literal["frame_diff", "dense_flow", "sparse_flow"]


class MotionAnalyzer:
    """Analyze pixel-level motion across consecutive video frames."""

    def __init__(
        self,
        method: MotionMethod = "dense_flow",
        *,
        downscale_width: int = 320,
        active_threshold: float = 1.0,
        low_motion_threshold: float = 0.5,
        high_motion_threshold: float = 3.0,
        min_interval_duration: float = 0.5,
    ) -> None:
        self.method: MotionMethod = method
        self.downscale_width = max(64, int(downscale_width))
        self.active_threshold = float(active_threshold)
        self.low_motion_threshold = float(low_motion_threshold)
        self.high_motion_threshold = float(high_motion_threshold)
        self.min_interval_duration = max(0.0, float(min_interval_duration))

    def _prepare_gray(self, frame: Frame) -> np.ndarray:
        gray = frame_to_gray(frame)
        h, w = gray.shape[:2]
        if w > self.downscale_width:
            new_h = max(32, int(round(h * (self.downscale_width / w))))
            gray = cv2.resize(gray, (self.downscale_width, new_h), interpolation=cv2.INTER_AREA)
        return gray

    def measure_pair(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[float, float, float, float, float]:
        """Compute (mean, median, max, p95, active_ratio) between two grayscale frames."""
        if self.method == "frame_diff":
            diff = cv2.absdiff(prev_gray, curr_gray).astype(np.float32)
            # Normalize slightly so magnitudes are comparable to small pixel displacements
            mags = diff / 10.0
        elif self.method == "dense_flow":
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray,
                curr_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
            mags = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        elif self.method == "sparse_flow":
            pts = cv2.goodFeaturesToTrack(
                prev_gray,
                maxCorners=200,
                qualityLevel=0.01,
                minDistance=8,
                blockSize=7,
            )
            if pts is None or len(pts) == 0:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None)
            if next_pts is None or status is None:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            valid = status.flatten() == 1
            if not np.any(valid):
                return 0.0, 0.0, 0.0, 0.0, 0.0
            disp = next_pts[valid] - pts[valid]
            mags = np.linalg.norm(disp, axis=-1)
        else:
            raise ValueError(f"Unsupported motion method: {self.method}")

        mean_v = float(np.mean(mags))
        median_v = float(np.median(mags))
        max_v = float(np.max(mags))
        p95_v = float(np.percentile(mags, 95))
        active = float(np.mean(mags >= self.active_threshold))
        return mean_v, median_v, max_v, p95_v, active

    def _extract_intervals(
        self,
        per_frame: list[FrameMotion],
        kind: str,
    ) -> list[MotionInterval]:
        intervals: list[MotionInterval] = []
        active_group: list[FrameMotion] = []

        def matches(fm: FrameMotion) -> bool:
            if kind == "low":
                return fm.mean_magnitude <= self.low_motion_threshold
            return fm.mean_magnitude >= self.high_motion_threshold

        for fm in per_frame:
            if matches(fm):
                active_group.append(fm)
            else:
                if active_group:
                    dur = active_group[-1].timestamp - active_group[0].timestamp
                    if dur >= self.min_interval_duration:
                        intervals.append(
                            MotionInterval(
                                kind=kind,
                                start_timestamp=active_group[0].timestamp,
                                end_timestamp=active_group[-1].timestamp,
                                duration=round(dur, 6),
                                start_frame=int(active_group[0].frame_index or 0),
                                end_frame=int(active_group[-1].frame_index or 0),
                                mean_magnitude=round(float(np.mean([x.mean_magnitude for x in active_group])), 6),
                            )
                        )
                    active_group = []

        if active_group:
            dur = active_group[-1].timestamp - active_group[0].timestamp
            if dur >= self.min_interval_duration:
                intervals.append(
                    MotionInterval(
                        kind=kind,
                        start_timestamp=active_group[0].timestamp,
                        end_timestamp=active_group[-1].timestamp,
                        duration=round(dur, 6),
                        start_frame=int(active_group[0].frame_index or 0),
                        end_frame=int(active_group[-1].frame_index or 0),
                        mean_magnitude=round(float(np.mean([x.mean_magnitude for x in active_group])), 6),
                    )
                )
        return intervals

    def analyze(
        self,
        source: VideoReader | Iterable[Frame],
        *,
        sample_every_n: int = 1,
    ) -> MotionStats:
        """Analyze motion across a VideoReader or Frame iterable."""
        iterator = source.iter_frames() if isinstance(source, VideoReader) else iter(source)
        step = max(1, int(sample_every_n))

        prev_gray: np.ndarray | None = None
        per_frame: list[FrameMotion] = []

        for idx, frame in enumerate(iterator):
            if idx % step != 0:
                continue
            curr_gray = self._prepare_gray(frame)
            if prev_gray is None:
                prev_gray = curr_gray
                continue
            mean_v, med_v, max_v, p95_v, active = self.measure_pair(prev_gray, curr_gray)
            per_frame.append(
                FrameMotion(
                    frame_index=frame.frame_index if frame.frame_index is not None else idx,
                    timestamp=frame.timestamp,
                    mean_magnitude=round(mean_v, 6),
                    median_magnitude=round(med_v, 6),
                    max_magnitude=round(max_v, 6),
                    p95_magnitude=round(p95_v, 6),
                    active_ratio=round(active, 6),
                )
            )
            prev_gray = curr_gray

        if not per_frame:
            return MotionStats(
                method=self.method,
                sample_count=0,
                mean_magnitude=0.0,
                median_magnitude=0.0,
                p95_magnitude=0.0,
                max_magnitude=0.0,
                histogram_bins=(),
                histogram_counts=(),
                low_motion_intervals=(),
                high_motion_intervals=(),
                per_frame=(),
            )

        means = np.array([f.mean_magnitude for f in per_frame], dtype=np.float64)
        counts, edges = np.histogram(means, bins=10)

        return MotionStats(
            method=self.method,
            sample_count=len(per_frame),
            mean_magnitude=round(float(np.mean(means)), 6),
            median_magnitude=round(float(np.median(means)), 6),
            p95_magnitude=round(float(np.percentile(means, 95)), 6),
            max_magnitude=round(float(np.max([f.max_magnitude for f in per_frame])), 6),
            histogram_bins=tuple(round(float(e), 6) for e in edges),
            histogram_counts=tuple(int(c) for c in counts),
            low_motion_intervals=tuple(self._extract_intervals(per_frame, "low")),
            high_motion_intervals=tuple(self._extract_intervals(per_frame, "high")),
            per_frame=tuple(per_frame),
        )
