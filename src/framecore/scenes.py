"""Shot boundary (scene) detection algorithms for FrameCore.

Note on transition types:
Abrupt shot boundaries (hard cuts) produce sharp frame-to-frame discontinuities and
are the primary target of these detectors. Gradual transitions (slow dissolves,
fades, wipes) evolve over many frames and are inherently harder to localize with
pairwise frame differences; threshold tuning or longer temporal windows may be
required and gradual transitions are not guaranteed to be detected accurately.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import cv2
import numpy as np

from ._cv_utils import frame_to_gray, frame_to_hsv
from .reader import VideoReader
from .types import Frame, SceneBoundary

SceneMethod = Literal["histogram", "frame_diff", "content", "adaptive"]


class SceneDetector:
    """Detect shot boundaries in a video stream or frame iterable."""

    def __init__(
        self,
        method: SceneMethod = "histogram",
        *,
        threshold: float | None = None,
        min_scene_duration: float = 0.5,
        adaptive_window: int = 15,
        adaptive_sigma: float = 3.0,
        downscale_width: int = 160,
    ) -> None:
        self.method: SceneMethod = method
        if threshold is None:
            defaults = {
                "histogram": 0.35,
                "frame_diff": 0.18,
                "content": 0.25,
                "adaptive": 0.12,  # minimum floor above rolling baseline
            }
            self.threshold = defaults[method]
        else:
            self.threshold = float(threshold)
        self.min_scene_duration = max(0.0, float(min_scene_duration))
        self.adaptive_window = max(3, int(adaptive_window))
        self.adaptive_sigma = float(adaptive_sigma)
        self.downscale_width = max(32, int(downscale_width))

    def _resize_small(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if w <= self.downscale_width:
            return img
        new_h = max(16, int(round(h * (self.downscale_width / w))))
        return cv2.resize(img, (self.downscale_width, new_h), interpolation=cv2.INTER_AREA)

    def _features(self, frame: Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gray = self._resize_small(frame_to_gray(frame))
        hsv = self._resize_small(frame_to_hsv(frame))
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
        edges = cv2.Canny(gray, 50, 150)
        return gray, hist.flatten(), edges

    def _pair_score(
        self,
        prev_feat: tuple[np.ndarray, np.ndarray, np.ndarray],
        curr_feat: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> float:
        g0, h0, e0 = prev_feat
        g1, h1, e1 = curr_feat
        if self.method == "histogram":
            # L1 histogram distance in [0, 2], normalize to [0, 1]
            return float(0.5 * np.abs(h1 - h0).sum())
        if self.method == "frame_diff":
            return float(np.abs(g1.astype(np.float32) - g0.astype(np.float32)).mean() / 255.0)
        if self.method == "content":
            hist_dist = float(0.5 * np.abs(h1 - h0).sum())
            luma_dist = float(np.abs(g1.astype(np.float32) - g0.astype(np.float32)).mean() / 255.0)
            edge_dist = float(np.abs(e1.astype(np.float32) - e0.astype(np.float32)).mean() / 255.0)
            return 0.5 * hist_dist + 0.3 * luma_dist + 0.2 * edge_dist
        # adaptive uses combined content metric for raw signal
        hist_dist = float(0.5 * np.abs(h1 - h0).sum())
        luma_dist = float(np.abs(g1.astype(np.float32) - g0.astype(np.float32)).mean() / 255.0)
        return 0.6 * hist_dist + 0.4 * luma_dist

    def detect(
        self,
        source: VideoReader | Iterable[Frame],
        *,
        extract_representatives: bool = False,
    ) -> list[SceneBoundary]:
        """Detect scenes in a VideoReader or Frame stream without buffering all frames."""
        iterator = source.iter_frames() if isinstance(source, VideoReader) else iter(source)

        scores: list[float] = []
        timestamps: list[float] = []
        frame_indices: list[int | None] = []

        prev_feat = None
        for seq_idx, frame in enumerate(iterator):
            feat = self._features(frame)
            timestamps.append(frame.timestamp)
            frame_indices.append(frame.frame_index if frame.frame_index is not None else seq_idx)
            if prev_feat is None:
                scores.append(0.0)
            else:
                scores.append(self._pair_score(prev_feat, feat))
            prev_feat = feat

        if not timestamps:
            return []

        n = len(timestamps)
        # Identify cut indices
        cut_indices: list[int] = [0]
        cut_scores: list[float] = [0.0]

        for i in range(1, n):
            score = scores[i]
            is_cut = False
            if self.method == "adaptive":
                lo = max(1, i - self.adaptive_window)
                hi = min(n, i + self.adaptive_window + 1)
                neighborhood = [scores[j] for j in range(lo, hi) if j != i]
                if neighborhood:
                    mean_v = float(np.mean(neighborhood))
                    std_v = float(np.std(neighborhood))
                    dyn_thresh = max(self.threshold, mean_v + self.adaptive_sigma * std_v)
                    is_cut = score >= dyn_thresh
                else:
                    is_cut = score >= self.threshold
            else:
                is_cut = score >= self.threshold

            if is_cut:
                prev_cut_ts = timestamps[cut_indices[-1]]
                if timestamps[i] - prev_cut_ts >= self.min_scene_duration:
                    cut_indices.append(i)
                    cut_scores.append(score)

        # Build SceneBoundary list
        scenes: list[SceneBoundary] = []
        for s_idx, start_pos in enumerate(cut_indices):
            end_pos = (cut_indices[s_idx + 1] - 1) if (s_idx + 1 < len(cut_indices)) else (n - 1)
            start_ts = timestamps[start_pos]
            end_ts = timestamps[end_pos]
            # Use next cut timestamp for full interval duration if available
            next_ts = timestamps[cut_indices[s_idx + 1]] if (s_idx + 1 < len(cut_indices)) else end_ts
            duration = max(0.0, round(next_ts - start_ts, 6))
            rep_pos = (start_pos + end_pos) // 2
            rep_frame_idx = int(frame_indices[rep_pos] or rep_pos)
            rep_ts = timestamps[rep_pos]

            rep_frame: Frame | None = None
            if extract_representatives and isinstance(source, VideoReader):
                rep_frame = source.seek(rep_ts)

            scenes.append(
                SceneBoundary(
                    scene_index=s_idx,
                    start_frame=int(frame_indices[start_pos] or start_pos),
                    end_frame=int(frame_indices[end_pos] or end_pos),
                    start_timestamp=round(start_ts, 6),
                    end_timestamp=round(end_ts, 6),
                    duration=duration,
                    representative_frame_index=rep_frame_idx,
                    representative_timestamp=round(rep_ts, 6),
                    score=round(float(cut_scores[s_idx]), 6),
                    method=self.method,
                    representative_frame=rep_frame,
                )
            )
        return scenes
