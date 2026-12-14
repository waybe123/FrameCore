"""Tests for VideoReader engine, multi-format decoding, seeking, VFR, and TemporalSampler."""

from __future__ import annotations

from pathlib import Path

import pytest

from framecore import (
    BackendUnavailableError,
    SeekError,
    TemporalSampler,
    VideoReader,
    detect_hardware,
)


def test_multi_container_metadata_and_sequential_decode(multi_container_videos: dict[str, Path]) -> None:
    for ext, path in multi_container_videos.items():
        with VideoReader(path, backend="pyav") as reader:
            meta = reader.metadata
            assert meta.width == 160
            assert meta.height == 120
            assert meta.backend == "pyav"
            assert meta.duration > 0.5
            frames = list(reader)
            assert len(frames) == 15, f"Expected 15 frames for {ext}, got {len(frames)}"
            assert frames[0].metadata.original_resolution == (160, 120)
            assert frames[0].frame_index == 0
            assert frames[-1].frame_index == 14


def test_opencv_backend_sequential_and_seek(synthetic_video: tuple[Path, object]) -> None:
    path, _ = synthetic_video
    with VideoReader(path, backend="opencv", color_space="BGR") as reader:
        assert reader.metadata.backend == "opencv"
        f0 = reader.read_frame()
        assert f0 is not None
        assert f0.metadata.color_space == "BGR"
        assert f0.data.shape == (360, 640, 3)

        f_seek = reader.seek(2.0)
        assert f_seek is not None
        assert f_seek.timestamp >= 1.8


def test_pyav_timestamp_seeking_accuracy(synthetic_video: tuple[Path, object]) -> None:
    path, _ = synthetic_video
    with VideoReader(path, backend="pyav") as reader:
        for target in (0.0, 1.5, 3.2, 5.0):
            frame = reader.seek(target)
            assert frame is not None
            assert abs(frame.timestamp - target) <= 0.12
            if target > 0:
                # Direct seek after keyframe does not guarantee exact global frame_index
                assert frame.frame_index is None
            else:
                assert frame.frame_index == 0

        with pytest.raises(SeekError):
            reader.seek(-0.5)


def test_vfr_timestamp_handling_and_sampling(vfr_video: tuple[Path, list[float]]) -> None:
    path, expected_ts = vfr_video
    with VideoReader(path, backend="pyav") as reader:
        assert reader.metadata.is_vfr is True
        frames = list(reader)
        assert len(frames) == len(expected_ts)
        # Verify timestamps follow actual PTS rather than uniform nominal 30fps index/fps
        for fr, exp in zip(frames, expected_ts, strict=True):
            assert abs(fr.timestamp - exp) <= 0.02

        # Target 5 fps => 0.2s intervals: in the 10fps region frames are 0.1s apart (every 2nd),
        # in the 30fps region frames are ~0.033s apart (every ~6th).
        sampler = TemporalSampler(method="fps", fps=5.0)
        sampled = list(sampler.sample(reader))
        assert len(sampled) >= 8
        for a, b in zip(sampled, sampled[1:], strict=False):
            assert (b.timestamp - a.timestamp) >= 0.18


def test_all_sampling_strategies(synthetic_video: tuple[Path, object]) -> None:
    path, _ = synthetic_video
    with VideoReader(path, backend="pyav") as reader:
        every10 = list(TemporalSampler("every_n", every_n=10).sample(reader))
        assert len(every10) == 18
        assert every10[0].frame_index == 0
        assert every10[1].frame_index == 10

        interval = list(TemporalSampler("interval", interval=1.0).sample(reader))
        assert 5 <= len(interval) <= 7

        uniform = list(TemporalSampler("uniform", count=6).sample(reader))
        assert len(uniform) == 6
        assert uniform[-1].timestamp >= uniform[0].timestamp

        r1 = [f.timestamp for f in TemporalSampler("random", count=5, seed=7).sample(reader)]
        r2 = [f.timestamp for f in TemporalSampler("random", count=5, seed=7).sample(reader)]
        assert len(r1) == 5
        assert r1 == r2

        keyframes = list(TemporalSampler("keyframe").sample(reader))
        assert len(keyframes) >= 1
        assert all(f.metadata.is_keyframe for f in keyframes)

        scenes = list(TemporalSampler("scene", scene_threshold=0.35, min_scene_duration=0.25).sample(reader))
        assert len(scenes) >= 4

        motion = list(TemporalSampler("motion", motion_threshold=1.5).sample(reader))
        assert 1 <= len(motion) < 180


def test_keyframe_sampling_requires_pyav(synthetic_video: tuple[Path, object]) -> None:
    path, _ = synthetic_video
    with VideoReader(path, backend="opencv") as reader, pytest.raises(BackendUnavailableError):
        list(TemporalSampler("keyframe").sample(reader))


def test_real_sample_videos_integration(real_sample_videos: dict[str, Path]) -> None:
    if not real_sample_videos:
        pytest.skip("Real CC0 sample videos not present.")

    if "flower.mp4" in real_sample_videos:
        with VideoReader(real_sample_videos["flower.mp4"], backend="pyav") as reader:
            meta = reader.metadata
            assert meta.width == 960
            assert meta.height == 540
            assert meta.codec == "h264"
            assert len(meta.audio_streams) == 1
            assert meta.audio_streams[0].codec == "aac"
            sampled = list(TemporalSampler("fps", fps=2.0).sample(reader))
            assert 9 <= len(sampled) <= 12

    if "flower.webm" in real_sample_videos:
        with VideoReader(real_sample_videos["flower.webm"], backend="pyav") as reader:
            meta = reader.metadata
            assert meta.width == 960
            assert meta.height == 540
            assert meta.codec == "vp8"
            assert len(meta.audio_streams) == 1
            frames = list(reader.iter_frames(max_frames=20))
            assert len(frames) == 20


def test_hwaccel_cuda_if_supported(synthetic_video: tuple[Path, object]) -> None:
    caps = detect_hardware()
    if caps.recommended_hwaccel != "cuda":
        pytest.skip("NVIDIA CUDA hardware decoder not available on this host.")
    path, _ = synthetic_video
    with VideoReader(path, backend="pyav", hwaccel="cuda") as reader:
        assert reader.metadata.is_hwaccel_active is True
        assert reader.metadata.hwaccel == "cuda"
        frames = list(reader.iter_frames(max_frames=10))
        assert len(frames) == 10
