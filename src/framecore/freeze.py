"""Black frame, near-black frame, frozen frame, and long static interval detection.

Note: Purely static camera footage (e.g., locked tripod shot of an unchanging scene)
produces near-zero inter-frame differences similar to technical video freeze frames
and cannot always be distinguished from true decoder/encoder freeze events using
pixel values alone.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from ._cv_utils import frame_to_gray
from .reader import VideoReader
from .types import Frame, FreezeInterval


class FreezeDetector:
    """Detect black, near-black, frozen, and long static intervals in video streams."""

    def __init__(
        self,
        *,
        black_luma_threshold: float = 8.0,
        near_black_luma_threshold: float = 22.0,
        black_pixel_ratio: float = 0.98,
        freeze_diff_threshold: float = 0.5,
        min_freeze_duration: float = 0.5,
        min_static_duration: float = 2.0,
    ) -> None:
        self.black_luma_threshold = float(black_luma_threshold)
        self.near_black_luma_threshold = float(near_black_luma_threshold)
        self.black_pixel_ratio = float(black_pixel_ratio)
        self.freeze_diff_threshold = float(freeze_diff_threshold)
        self.min_freeze_duration = max(0.0, float(min_freeze_duration))
        self.min_static_duration = max(self.min_freeze_duration, float(min_static_duration))

    @staticmethod
    def _close_run(
        run: list[tuple[int, float, float]],
        kind: str,
        min_duration: float,
    ) -> FreezeInterval | None:
        if not run:
            return None
        start_idx, start_ts, _ = run[0]
        end_idx, end_ts, _ = run[-1]
        dur = max(0.0, end_ts - start_ts)
        # Allow single-frame black intervals if min_duration == 0, otherwise require min_duration
        if dur < min_duration and not (min_duration == 0.0 and len(run) >= 1):
            return None
        return FreezeInterval(
            kind=kind,
            start_frame=start_idx,
            end_frame=end_idx,
            start_timestamp=round(start_ts, 6),
            end_timestamp=round(end_ts, 6),
            duration=round(dur, 6),
            frame_count=len(run),
            mean_score=round(float(np.mean([r[2] for r in run])), 6),
        )

    def detect(self, source: VideoReader | Iterable[Frame]) -> list[FreezeInterval]:
        """Scan frames sequentially and report black, near-black, frozen, and static intervals."""
        iterator = source.iter_frames() if isinstance(source, VideoReader) else iter(source)

        intervals: list[FreezeInterval] = []
        black_run: list[tuple[int, float, float]] = []
        near_black_run: list[tuple[int, float, float]] = []
        freeze_run: list[tuple[int, float, float]] = []

        prev_gray: np.ndarray | None = None
        prev_idx: int = 0
        prev_ts: float = 0.0

        for seq_idx, frame in enumerate(iterator):
            idx = frame.frame_index if frame.frame_index is not None else seq_idx
            ts = frame.timestamp
            gray = frame_to_gray(frame)
            mean_luma = float(np.mean(gray))
            dark_ratio = float(np.mean(gray <= self.near_black_luma_threshold))

            # Black vs near-black classification
            if mean_luma <= self.black_luma_threshold and dark_ratio >= self.black_pixel_ratio:
                black_run.append((idx, ts, mean_luma))
                if near_black_run:
                    closed = self._close_run(near_black_run, "near_black", 0.0)
                    if closed:
                        intervals.append(closed)
                    near_black_run = []
            elif mean_luma <= self.near_black_luma_threshold and dark_ratio >= self.black_pixel_ratio:
                near_black_run.append((idx, ts, mean_luma))
                if black_run:
                    closed = self._close_run(black_run, "black", 0.0)
                    if closed:
                        intervals.append(closed)
                    black_run = []
            else:
                if black_run:
                    closed = self._close_run(black_run, "black", 0.0)
                    if closed:
                        intervals.append(closed)
                    black_run = []
                if near_black_run:
                    closed = self._close_run(near_black_run, "near_black", 0.0)
                    if closed:
                        intervals.append(closed)
                    near_black_run = []

            # Freeze / repeated frame sequence classification
            if prev_gray is not None:
                diff = float(cv2.absdiff(prev_gray, gray).mean())
                if diff <= self.freeze_diff_threshold:
                    if not freeze_run:
                        freeze_run.append((prev_idx, prev_ts, diff))
                    freeze_run.append((idx, ts, diff))
                else:
                    if freeze_run:
                        dur = freeze_run[-1][1] - freeze_run[0][1]
                        kind = "static" if dur >= self.min_static_duration else "frozen"
                        closed = self._close_run(freeze_run, kind, self.min_freeze_duration)
                        if closed:
                            intervals.append(closed)
                        freeze_run = []

            prev_gray = gray
            prev_idx = idx
            prev_ts = ts

        if black_run:
            closed = self._close_run(black_run, "black", 0.0)
            if closed:
                intervals.append(closed)
        if near_black_run:
            closed = self._close_run(near_black_run, "near_black", 0.0)
            if closed:
                intervals.append(closed)
        if freeze_run:
            dur = freeze_run[-1][1] - freeze_run[0][1]
            kind = "static" if dur >= self.min_static_duration else "frozen"
            closed = self._close_run(freeze_run, kind, self.min_freeze_duration)
            if closed:
                intervals.append(closed)

        intervals.sort(key=lambda item: (item.start_timestamp, item.start_frame))
        return intervals
