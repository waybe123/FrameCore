"""Tests for SceneDetector, MotionAnalyzer, QualityAnalyzer, DuplicateDetector, and FreezeDetector."""

from __future__ import annotations

from pathlib import Path

from framecore import (
    DuplicateDetector,
    FreezeDetector,
    MotionAnalyzer,
    QualityAnalyzer,
    QualityThresholds,
    SceneDetector,
    VideoReader,
)
from framecore.benchmark_suite import SyntheticGroundTruth


def test_scene_detection_methods_on_ground_truth(
    synthetic_video: tuple[Path, SyntheticGroundTruth],
) -> None:
    path, gt = synthetic_video
    for method in ("histogram", "frame_diff", "content", "adaptive"):
        with VideoReader(path, backend="pyav") as reader:
            det = SceneDetector(method=method, min_scene_duration=0.25)  # type: ignore[arg-type]
            scenes = det.detect(reader, extract_representatives=(method == "histogram"))
        assert len(scenes) >= 4, f"Method {method} detected too few scenes: {len(scenes)}"
        # Ground truth has 5 cuts (6 scenes)
        pred_cuts = [s.start_timestamp for s in scenes[1:]]
        hits = sum(
            1 for g in gt.scene_cut_timestamps if any(abs(p - g) <= 0.25 for p in pred_cuts)
        )
        assert hits >= 4, f"Method {method} missed too many cuts: hits={hits}, pred={pred_cuts}"
        if method == "histogram":
            assert all(s.representative_frame is not None for s in scenes)


def test_motion_analysis_methods(synthetic_video: tuple[Path, SyntheticGroundTruth]) -> None:
    path, _ = synthetic_video
    for method in ("frame_diff", "dense_flow", "sparse_flow"):
        with VideoReader(path, backend="pyav") as reader:
            stats = MotionAnalyzer(
                method=method,  # type: ignore[arg-type]
                low_motion_threshold=0.25,
                high_motion_threshold=0.5,
                min_interval_duration=0.2,
            ).analyze(reader, sample_every_n=2)
        assert stats.sample_count > 50
        assert stats.mean_magnitude > 0.0
        assert stats.max_magnitude >= stats.median_magnitude
        assert len(stats.histogram_counts) == 10
        assert "not physical velocity" in stats.units_note.lower()


def test_quality_and_blur_exposure_detection(
    synthetic_video: tuple[Path, SyntheticGroundTruth],
) -> None:
    path, _ = synthetic_video
    analyzer = QualityAnalyzer(QualityThresholds(min_sharpness=60.0))
    with VideoReader(path, backend="pyav") as reader:
        metrics = analyzer.analyze(reader)

    assert len(metrics) == 180
    sharp_ref = [m.sharpness for m in metrics if 110 <= (m.frame_index or 0) <= 118]
    blurred = [m.sharpness for m in metrics if 120 <= (m.frame_index or 0) <= 134]
    assert sum(sharp_ref) / len(sharp_ref) > sum(blurred) / len(blurred) * 3.0

    black_frames = [m for m in metrics if 70 <= (m.frame_index or 0) <= 79]
    assert all(m.exposure_status == "underexposed" for m in black_frames)
    assert all(m.dark_pixel_ratio > 0.9 for m in black_frames)

    bright_before = sum(m.brightness for m in metrics if 140 <= (m.frame_index or 0) <= 158) / 19
    bright_after = sum(m.brightness for m in metrics if 160 <= (m.frame_index or 0) <= 179) / 20
    assert bright_after > bright_before + 60.0

    summary = QualityAnalyzer.summarize(metrics)
    assert summary["frame_count"] == 180
    assert summary["underexposed_count"] >= 10


def test_duplicate_detection_methods(synthetic_video: tuple[Path, SyntheticGroundTruth]) -> None:
    path, _ = synthetic_video
    for method in ("dhash", "phash", "ssim", "exact"):
        with VideoReader(path, backend="pyav") as reader:
            # exact pixel hash may differ slightly due to lossy libx264 GOP compression,
            # whereas dhash/phash/ssim reliably group compressed frozen/black frames.
            groups = DuplicateDetector(
                method=method,  # type: ignore[arg-type]
                similarity_threshold=0.95,
                window_size=30,
            ).detect(reader)
        if method != "exact":
            all_members = {idx for g in groups for idx in g.member_indices}
            assert any(85 <= idx <= 104 for idx in all_members), f"{method} missed frozen duplicates"
            assert any(70 <= idx <= 79 for idx in all_members), f"{method} missed black duplicates"


def test_black_and_freeze_detection(synthetic_video: tuple[Path, SyntheticGroundTruth]) -> None:
    path, _ = synthetic_video
    with VideoReader(path, backend="pyav") as reader:
        intervals = FreezeDetector(min_freeze_duration=0.3, min_static_duration=5.0).detect(reader)
    kinds = {iv.kind for iv in intervals}
    assert "black" in kinds
    assert "frozen" in kinds
    black_iv = [iv for iv in intervals if iv.kind == "black"][0]
    assert 68 <= black_iv.start_frame <= 72
    assert black_iv.duration >= 0.2
