"""Tests for security validation, PyTorch IterableDataset sharding, and CLI subcommands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from framecore import SecurityConfig, SecurityValidationError, UnsupportedFormatError, VideoReader
from framecore.cli import main as cli_main
from framecore.security import run_safe_subprocess


def test_security_validations(tmp_path: Path, synthetic_video: tuple[Path, object]) -> None:
    with pytest.raises(SecurityValidationError):
        VideoReader("http://example.com/video.mp4")
    with pytest.raises(SecurityValidationError):
        VideoReader("pipe:0")
    with pytest.raises(SecurityValidationError):
        VideoReader("bad\x00path.mp4")

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    with pytest.raises(SecurityValidationError):
        VideoReader(empty_file)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        VideoReader(bad_ext)

    synth_path, _ = synthetic_video
    tiny_cfg = SecurityConfig(max_file_size_bytes=100)
    with pytest.raises(SecurityValidationError):
        VideoReader(synth_path, security=tiny_cfg)

    dim_cfg = SecurityConfig(max_width=100, max_height=100)
    with pytest.raises(SecurityValidationError):
        VideoReader(synth_path, security=dim_cfg)

    proc = run_safe_subprocess([sys.executable, "-c", "print('safe')"], timeout=5.0)
    assert proc.returncode == 0
    assert "safe" in proc.stdout


def test_pytorch_iterable_dataset_and_sharding(multi_container_videos: dict[str, Path]) -> None:
    torch = pytest.importorskip("torch")
    from framecore.pytorch import FrameCoreIterableDataset, create_dataloader

    paths = [
        multi_container_videos["mp4"],
        multi_container_videos["mov"],
        multi_container_videos["mkv"],
    ]
    ds = FrameCoreIterableDataset(
        paths,
        fps=5.0,
        resize=(128, 128),
        normalize=True,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    loader = create_dataloader(ds, batch_size=4, num_workers=0)
    batches = list(loader)
    assert len(batches) >= 2
    tensor_batch, meta_batch = batches[0]
    assert isinstance(tensor_batch, torch.Tensor)
    assert tensor_batch.ndim == 4
    assert tensor_batch.shape[1:] == (3, 128, 128)
    assert len(meta_batch["source_video_id"]) == tensor_batch.shape[0]

    # Multi-worker DataLoader sharding check: verify total frames equal single-worker count
    ds_no_meta = FrameCoreIterableDataset(paths, every_n=5, resize=(64, 64), return_metadata=False)
    single_count = sum(b.shape[0] for b in create_dataloader(ds_no_meta, batch_size=4, num_workers=0))
    multi_count = sum(b.shape[0] for b in create_dataloader(ds_no_meta, batch_size=4, num_workers=2))
    assert single_count == multi_count
    assert single_count == 9  # 3 videos * (15 frames / every 5 = 3 frames)


def test_cli_subcommands_end_to_end(
    synthetic_video: tuple[Path, object],
    multi_container_videos: dict[str, Path],
    tmp_path: Path,
) -> None:
    synth_path, _ = synthetic_video

    # --version via subprocess
    ver = subprocess.run([sys.executable, "-m", "framecore.cli", "--version"], capture_output=True, text=True)
    assert ver.returncode == 0
    assert "framecore 1.0.0" in ver.stdout

    inspect_json = tmp_path / "inspect.json"
    assert cli_main(["inspect", str(synth_path), "--format", "json", "-o", str(inspect_json)]) == 0
    assert json.loads(inspect_json.read_text(encoding="utf-8"))["metadata"]["width"] == 640

    extract_dir = tmp_path / "cli_extract"
    assert (
        cli_main(
            [
                "extract",
                str(synth_path),
                "--output-dir",
                str(extract_dir),
                "--every-n",
                "45",
                "--resize",
                "320",
                "--image-format",
                "jpg",
            ]
        )
        == 0
    )
    assert (extract_dir / "frames_manifest.csv").exists()

    scenes_csv = tmp_path / "scenes.csv"
    assert cli_main(["scenes", str(synth_path), "--format", "csv", "-o", str(scenes_csv)]) == 0
    assert scenes_csv.exists()

    motion_csv = tmp_path / "motion.csv"
    assert (
        cli_main(
            ["motion", str(synth_path), "--method", "frame_diff", "--every-n", "5", "--format", "csv", "-o", str(motion_csv)]
        )
        == 0
    )
    assert motion_csv.exists()

    quality_csv = tmp_path / "quality.csv"
    assert cli_main(["quality", str(synth_path), "--every-n", "10", "--format", "csv", "-o", str(quality_csv)]) == 0
    assert quality_csv.exists()

    dedup_json = tmp_path / "dedup.json"
    assert cli_main(["deduplicate", str(synth_path), "--format", "json", "-o", str(dedup_json)]) == 0
    assert dedup_json.exists()

    batch_in = tmp_path / "cli_batch_in"
    batch_out = tmp_path / "cli_batch_out"
    batch_in.mkdir()
    (batch_in / "a.mp4").write_bytes(multi_container_videos["mp4"].read_bytes())
    assert cli_main(["batch", str(batch_in), "-d", str(batch_out), "--fps", "5"]) == 0
    assert (batch_out / "batch_summary.json").exists()

    bench_json = tmp_path / "bench.json"
    assert cli_main(["benchmark", "--quick", "--format", "json", "-o", str(bench_json)]) == 0
    bench_data = json.loads(bench_json.read_text(encoding="utf-8"))
    assert bench_data["synthetic_ground_truth"]["scene_detection"]["f1"] >= 0.8
