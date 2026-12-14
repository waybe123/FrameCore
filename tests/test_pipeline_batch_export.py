"""Tests for FramePipeline, letterbox coordinate mapping, BatchProcessor, cancellation, and DatasetExporter."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from framecore import (
    BatchProcessor,
    CancellationToken,
    DatasetExporter,
    FramePipeline,
    VideoReader,
    source_group_split,
)


def test_pipeline_chaining_resize_letterbox_and_coord_mapping(
    synthetic_video: tuple[Path, object],
) -> None:
    path, _ = synthetic_video
    with VideoReader(path, backend="pyav") as reader:
        pipe = (
            FramePipeline(reader)
            .sample(every_n=15)
            .letterbox(512, 512)
            .filter_black()
            .filter_blur(min_sharpness=5.0)
            .deduplicate(method="dhash", threshold=0.95)
            .limit(8)
        )
        frames = pipe.collect()

    assert 1 <= len(frames) <= 8
    fr = frames[0]
    assert fr.data.shape == (512, 512, 3)
    lb = fr.metadata.letterbox
    assert lb is not None
    assert lb.src_width == 640 and lb.src_height == 360
    assert lb.dst_width == 512 and lb.dst_height == 512

    # Round-trip bounding box coordinate mapping
    bx1, by1, bx2, by2 = 100.0, 50.0, 300.0, 250.0
    lx1, ly1, lx2, ly2 = lb.map_box(bx1, by1, bx2, by2)
    rx1, ry1, rx2, ry2 = lb.unmap_box(lx1, ly1, lx2, ly2)
    assert abs(rx1 - bx1) < 1e-4
    assert abs(ry1 - by1) < 1e-4
    assert abs(rx2 - bx2) < 1e-4
    assert abs(ry2 - by2) < 1e-4


def test_pipeline_crop_normalize_color_and_batches(synthetic_video: tuple[Path, object]) -> None:
    path, _ = synthetic_video
    with VideoReader(path, backend="pyav") as reader:
        pipe = (
            FramePipeline(reader)
            .sample(every_n=10)
            .resize(width=320)
            .center_crop(200, 120)
            .to_color("BGR")
            .normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
            .limit(5)
        )
        batches = list(pipe.batches(batch_size=2, drop_last=False, stack=True))

    assert len(batches) == 3
    arr0, metas0 = batches[0]
    assert isinstance(arr0, np.ndarray)
    assert arr0.shape == (2, 120, 200, 3)
    assert arr0.dtype == np.float32
    assert len(metas0) == 2
    assert metas0[0].color_space == "BGR"


def test_dataset_export_and_source_group_split(
    synthetic_video: tuple[Path, object],
    tmp_path: Path,
) -> None:
    path, _ = synthetic_video
    out_dir = tmp_path / "export_out"
    with VideoReader(path, backend="pyav") as reader:
        pipe = FramePipeline(reader).sample(every_n=30)
        exp = DatasetExporter.export_frames(pipe, out_dir, image_format="png")
        DatasetExporter.export_metadata(reader.metadata, out_dir / "video_metadata.json")

    assert exp["frames_exported"] == 6
    manifest = out_dir / "frames_manifest.csv"
    assert manifest.exists()
    with manifest.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6
    assert all((out_dir / r["file_path"]).exists() for r in rows)

    meta_json = json.loads((out_dir / "video_metadata.json").read_text(encoding="utf-8"))
    assert meta_json["width"] == 640

    # Source-group split leakage check across 5 synthetic video IDs
    records = [
        {"source_video_id": f"vid_{v}", "frame_index": f}
        for v in range(5)
        for f in range(4)
    ]
    splits = source_group_split(records, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 20
    train_ids = {r["source_video_id"] for r in splits["train"]}
    val_ids = {r["source_video_id"] for r in splits["val"]}
    test_ids = {r["source_video_id"] for r in splits["test"]}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_batch_processor_corrupt_isolation_and_cancellation(
    multi_container_videos: dict[str, Path],
    tmp_path: Path,
) -> None:
    in_dir = tmp_path / "batch_in"
    out_dir = tmp_path / "batch_out"
    in_dir.mkdir()

    # Copy two valid clips and create one corrupted mp4
    good1 = in_dir / "good1.mp4"
    good2 = in_dir / "good2.mkv"
    bad = in_dir / "corrupt.mp4"
    good1.write_bytes(multi_container_videos["mp4"].read_bytes())
    good2.write_bytes(multi_container_videos["mkv"].read_bytes())
    bad.write_bytes(b"NOT_A_VALID_MP4_HEADER_1234567890")

    progress_events: list[tuple[int, int]] = []
    proc = BatchProcessor(max_workers=2, timeout_seconds=30.0)
    res = proc.process_directory(
        in_dir,
        output_dir=out_dir,
        fps=5.0,
        on_progress=lambda done, total, _item: progress_events.append((done, total)),
    )
    assert res.total_videos == 3
    assert res.succeeded == 2
    assert res.failed == 1
    assert len(progress_events) == 3
    assert (out_dir / "batch_summary.json").exists()

    # Verify cancellation token halts remaining work
    token = CancellationToken()
    token.cancel()
    res_cancel = proc.process_files([good1, good2], cancellation_token=token)
    assert res_cancel.cancelled == 2
    assert res_cancel.succeeded == 0
