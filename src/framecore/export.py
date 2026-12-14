"""Dataset export helpers and source-group-based train/val/test splitting."""

from __future__ import annotations

import csv
import json
import os
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import cv2

from ._cv_utils import frame_to_rgb
from .security import validate_output_directory
from .types import (
    DuplicateGroup,
    Frame,
    FreezeInterval,
    MotionStats,
    QualityMetrics,
    SceneBoundary,
    VideoMetadata,
)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return path


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(fieldnames) if fieldnames else (list(rows[0].keys()) if rows else [])
    with path.open("w", encoding="utf-8", newline="") as fh:
        if cols:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    return path


class DatasetExporter:
    """Export extracted frames, manifests, and CV analysis reports."""

    @staticmethod
    def export_frames(
        frames: Iterable[Frame],
        output_dir: str | os.PathLike[str],
        *,
        image_format: Literal["jpg", "jpeg", "png"] = "jpg",
        jpeg_quality: int = 95,
        prefix: str = "frame",
        manifest_name: str = "frames_manifest.csv",
    ) -> dict[str, Any]:
        """Write frames as JPEG/PNG files and generate a provenance CSV manifest."""
        out_dir = validate_output_directory(output_dir)
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        fmt = image_format.lower()
        if fmt not in ("jpg", "jpeg", "png"):
            raise ValueError(f"Unsupported image_format '{image_format}'. Use 'jpg' or 'png'.")
        ext = "jpg" if fmt in ("jpg", "jpeg") else "png"

        rows: list[dict[str, Any]] = []
        saved_count = 0
        for seq_idx, frame in enumerate(frames):
            rgb = frame_to_rgb(frame)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            vid_id = frame.metadata.source_video_id
            filename = f"{prefix}_{vid_id}_{seq_idx:06d}.{ext}"
            out_path = frames_dir / filename

            params = (
                [int(cv2.IMWRITE_JPEG_QUALITY), int(max(1, min(100, jpeg_quality)))]
                if ext == "jpg"
                else [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
            )
            ok = cv2.imwrite(str(out_path), bgr, params)
            if not ok:
                raise OSError(f"Failed to write frame image to {out_path}")

            rows.append(
                {
                    "source_video_id": vid_id,
                    "sequence_index": seq_idx,
                    "frame_index": frame.frame_index if frame.frame_index is not None else "",
                    "timestamp": frame.timestamp,
                    "sampling_method": frame.metadata.sampling_method,
                    "original_width": frame.metadata.original_resolution[0],
                    "original_height": frame.metadata.original_resolution[1],
                    "output_width": frame.width,
                    "output_height": frame.height,
                    "is_keyframe": frame.metadata.is_keyframe if frame.metadata.is_keyframe is not None else "",
                    "file_path": str(out_path.relative_to(out_dir)).replace("\\", "/"),
                }
            )
            saved_count += 1

        manifest_fields = [
            "source_video_id",
            "sequence_index",
            "frame_index",
            "timestamp",
            "sampling_method",
            "original_width",
            "original_height",
            "output_width",
            "output_height",
            "is_keyframe",
            "file_path",
        ]
        manifest_path = _write_csv(out_dir / manifest_name, rows, manifest_fields)
        return {
            "frames_exported": saved_count,
            "frames_dir": str(frames_dir),
            "manifest_path": str(manifest_path),
            "records": rows,
        }

    @staticmethod
    def export_metadata(metadata: VideoMetadata, output_path: str | os.PathLike[str]) -> Path:
        return _write_json(Path(output_path), asdict(metadata))

    @staticmethod
    def export_scenes(
        scenes: Sequence[SceneBoundary],
        output_path: str | os.PathLike[str],
        *,
        fmt: Literal["json", "csv"] = "json",
    ) -> Path:
        rows = []
        for s in scenes:
            rows.append(
                {
                    "scene_index": s.scene_index,
                    "start_frame": s.start_frame,
                    "end_frame": s.end_frame,
                    "start_timestamp": s.start_timestamp,
                    "end_timestamp": s.end_timestamp,
                    "duration": s.duration,
                    "representative_frame_index": s.representative_frame_index,
                    "representative_timestamp": s.representative_timestamp,
                    "score": s.score,
                    "method": s.method,
                }
            )
        p = Path(output_path)
        if fmt == "csv":
            fields = [
                "scene_index",
                "start_frame",
                "end_frame",
                "start_timestamp",
                "end_timestamp",
                "duration",
                "representative_frame_index",
                "representative_timestamp",
                "score",
                "method",
            ]
            return _write_csv(p, rows, fields)
        return _write_json(p, rows)

    @staticmethod
    def export_quality(
        metrics: Sequence[QualityMetrics],
        output_path: str | os.PathLike[str],
        *,
        fmt: Literal["csv", "json"] = "csv",
    ) -> Path:
        rows = [asdict(m) for m in metrics]
        p = Path(output_path)
        if fmt == "json":
            return _write_json(p, rows)
        fields = [
            "frame_index",
            "timestamp",
            "brightness",
            "contrast",
            "sharpness",
            "gradient_magnitude",
            "entropy",
            "dark_pixel_ratio",
            "bright_pixel_ratio",
            "saturation",
            "noise_estimate",
            "is_blurry",
            "exposure_status",
            "quality_score",
        ]
        return _write_csv(p, rows, fields)

    @staticmethod
    def export_motion(
        stats: MotionStats,
        output_path: str | os.PathLike[str],
        *,
        fmt: Literal["csv", "json"] = "csv",
    ) -> Path:
        p = Path(output_path)
        if fmt == "json":
            payload = asdict(stats)
            return _write_json(p, payload)
        rows = [asdict(f) for f in stats.per_frame]
        fields = [
            "frame_index",
            "timestamp",
            "mean_magnitude",
            "median_magnitude",
            "max_magnitude",
            "p95_magnitude",
            "active_ratio",
        ]
        return _write_csv(p, rows, fields)

    @staticmethod
    def export_duplicates(
        groups: Sequence[DuplicateGroup],
        output_path: str | os.PathLike[str],
        *,
        fmt: Literal["json", "csv"] = "json",
    ) -> Path:
        p = Path(output_path)
        if fmt == "csv":
            rows = [
                {
                    "group_id": g.group_id,
                    "method": g.method,
                    "representative_index": g.representative_index,
                    "representative_timestamp": g.representative_timestamp,
                    "member_indices": ";".join(map(str, g.member_indices)),
                    "member_timestamps": ";".join(map(str, g.member_timestamps)),
                    "similarities": ";".join(map(str, g.similarities)),
                }
                for g in groups
            ]
            return _write_csv(
                p,
                rows,
                [
                    "group_id",
                    "method",
                    "representative_index",
                    "representative_timestamp",
                    "member_indices",
                    "member_timestamps",
                    "similarities",
                ],
            )
        return _write_json(p, [asdict(g) for g in groups])

    @staticmethod
    def export_freeze(
        intervals: Sequence[FreezeInterval],
        output_path: str | os.PathLike[str],
        *,
        fmt: Literal["json", "csv"] = "json",
    ) -> Path:
        rows = [asdict(iv) for iv in intervals]
        p = Path(output_path)
        if fmt == "csv":
            return _write_csv(
                p,
                rows,
                [
                    "kind",
                    "start_frame",
                    "end_frame",
                    "start_timestamp",
                    "end_timestamp",
                    "duration",
                    "frame_count",
                    "mean_score",
                ],
            )
        return _write_json(p, rows)

    @staticmethod
    def export_summary(summary: Mapping[str, Any], output_path: str | os.PathLike[str]) -> Path:
        return _write_json(Path(output_path), dict(summary))


def source_group_split(
    records: Sequence[Mapping[str, Any]],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    group_key: str = "source_video_id",
) -> dict[str, list[dict[str, Any]]]:
    """Split frame records into train/val/test strictly by source_video_id to prevent leakage.

    All frames sharing the same ``group_key`` value are assigned together to exactly
    one split. Note that when the number of distinct source videos is very small
    (< 3), some splits may be empty because a single video is never split across sets.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0 or min(train_ratio, val_ratio, test_ratio) < 0:
        raise ValueError("Split ratios must be non-negative and sum to a positive value.")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        gid = str(rec[group_key])
        groups[gid].append(dict(rec))

    group_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n = len(group_ids)
    if n == 0:
        return {"train": [], "val": [], "test": []}

    norm_train = train_ratio / total_ratio
    norm_val = val_ratio / total_ratio

    n_train = int(round(n * norm_train))
    n_val = int(round(n * norm_val))
    if n >= 3:
        if train_ratio > 0 and n_train == 0:
            n_train = 1
        if val_ratio > 0 and n_val == 0:
            n_val = 1
        if test_ratio > 0 and (n - n_train - n_val) <= 0:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
    elif n == 2 and test_ratio > 0 and n_train == 2:
        n_train = 1
        n_val = 0

    n_train = min(n, max(0, n_train))
    n_val = min(n - n_train, max(0, n_val))

    train_ids = group_ids[:n_train]
    val_ids = group_ids[n_train : n_train + n_val]
    test_ids = group_ids[n_train + n_val :]

    return {
        "train": [r for gid in train_ids for r in groups[gid]],
        "val": [r for gid in val_ids for r in groups[gid]],
        "test": [r for gid in test_ids for r in groups[gid]],
    }
