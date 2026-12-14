"""Heuristic frame and segment video quality assessment.

Note: Quality metrics and composite ``quality_score`` values are deterministic
computer-vision heuristics (Laplacian variance, gradient magnitude, histogram
statistics, entropy). They are NOT human-calibrated perceptual MOS scores.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from ._cv_utils import frame_to_gray, frame_to_hsv
from .reader import VideoReader
from .types import Frame, QualityMetrics


@dataclass(frozen=True, slots=True)
class QualityThresholds:
    """User-configurable thresholds for quality classification."""

    min_sharpness: float = 50.0
    min_brightness: float = 35.0
    max_brightness: float = 220.0
    dark_pixel_value: int = 20
    bright_pixel_value: int = 235
    max_dark_ratio: float = 0.70
    max_bright_ratio: float = 0.70


class QualityAnalyzer:
    """Compute per-frame and aggregate heuristic image quality metrics."""

    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def assess_frame(self, frame: Frame) -> QualityMetrics:
        """Compute quality indicators for a single Frame."""
        t = self.thresholds
        gray = frame_to_gray(frame)
        hsv = frame_to_hsv(frame)

        gray_f = gray.astype(np.float32)
        brightness = float(np.mean(gray_f))
        contrast = float(np.std(gray_f))

        lap = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = float(lap.var())

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = float(np.mean(np.sqrt(gx * gx + gy * gy)))

        # Shannon entropy of grayscale histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        prob = hist / max(float(hist.sum()), 1.0)
        nz = prob[prob > 0]
        entropy = float(-np.sum(nz * np.log2(nz)))

        dark_ratio = float(np.mean(gray <= t.dark_pixel_value))
        bright_ratio = float(np.mean(gray >= t.bright_pixel_value))
        saturation = float(np.mean(hsv[..., 1]))

        # Immerkaer fast noise variance estimation kernel
        h, w = gray.shape[:2]
        if h >= 3 and w >= 3:
            kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
            conv = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
            sigma_noise = float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6.0 * (w - 2) * (h - 2)))
        else:
            sigma_noise = 0.0

        is_blurry = sharpness < t.min_sharpness
        if brightness < t.min_brightness or dark_ratio > t.max_dark_ratio:
            exposure_status = "underexposed"
        elif brightness > t.max_brightness or bright_ratio > t.max_bright_ratio:
            exposure_status = "overexposed"
        else:
            exposure_status = "normal"

        # Heuristic composite score in [0, 100] (not a human perceptual MOS score)
        sharp_norm = min(1.0, sharpness / max(t.min_sharpness * 3.0, 1.0))
        contrast_norm = min(1.0, contrast / 64.0)
        entropy_norm = min(1.0, entropy / 7.5)
        exposure_penalty = 0.0 if exposure_status == "normal" else 0.35
        noise_penalty = min(0.25, sigma_noise / 40.0)
        raw_score = (0.45 * sharp_norm + 0.30 * contrast_norm + 0.25 * entropy_norm) - exposure_penalty - noise_penalty
        quality_score = round(max(0.0, min(100.0, raw_score * 100.0)), 2)

        return QualityMetrics(
            frame_index=frame.frame_index,
            timestamp=frame.timestamp,
            brightness=round(brightness, 4),
            contrast=round(contrast, 4),
            sharpness=round(sharpness, 4),
            gradient_magnitude=round(grad_mag, 4),
            entropy=round(entropy, 4),
            dark_pixel_ratio=round(dark_ratio, 6),
            bright_pixel_ratio=round(bright_ratio, 6),
            saturation=round(saturation, 4),
            noise_estimate=round(sigma_noise, 4),
            is_blurry=is_blurry,
            exposure_status=exposure_status,
            quality_score=quality_score,
        )

    def analyze(
        self,
        source: VideoReader | Iterable[Frame],
        *,
        sample_every_n: int = 1,
    ) -> list[QualityMetrics]:
        """Assess quality across a VideoReader or Frame iterable."""
        iterator = source.iter_frames() if isinstance(source, VideoReader) else iter(source)
        step = max(1, int(sample_every_n))
        results: list[QualityMetrics] = []
        for idx, frame in enumerate(iterator):
            if idx % step == 0:
                results.append(self.assess_frame(frame))
        return results

    @staticmethod
    def summarize(metrics: list[QualityMetrics]) -> dict[str, float | int]:
        """Compute aggregate summary statistics over frame quality metrics."""
        if not metrics:
            return {"frame_count": 0}
        return {
            "frame_count": len(metrics),
            "mean_brightness": round(float(np.mean([m.brightness for m in metrics])), 4),
            "mean_contrast": round(float(np.mean([m.contrast for m in metrics])), 4),
            "mean_sharpness": round(float(np.mean([m.sharpness for m in metrics])), 4),
            "min_sharpness": round(float(np.min([m.sharpness for m in metrics])), 4),
            "mean_entropy": round(float(np.mean([m.entropy for m in metrics])), 4),
            "mean_noise_estimate": round(float(np.mean([m.noise_estimate for m in metrics])), 4),
            "mean_quality_score": round(float(np.mean([m.quality_score for m in metrics])), 2),
            "blurry_frame_count": sum(1 for m in metrics if m.is_blurry),
            "underexposed_count": sum(1 for m in metrics if m.exposure_status == "underexposed"),
            "overexposed_count": sum(1 for m in metrics if m.exposure_status == "overexposed"),
        }
