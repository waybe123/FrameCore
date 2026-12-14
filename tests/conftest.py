"""Shared pytest fixtures for FrameCore unit and integration tests."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from framecore.benchmark_suite import SyntheticGroundTruth, generate_synthetic_benchmark_video


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, SyntheticGroundTruth]:
    d = tmp_path_factory.mktemp("synth")
    p = d / "synthetic_gt.mp4"
    gt = generate_synthetic_benchmark_video(p)
    return p, gt


@pytest.fixture(scope="session")
def vfr_video(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[float]]:
    """Create a genuine Variable Frame Rate MP4 with known non-uniform PTS timestamps."""
    d = tmp_path_factory.mktemp("vfr")
    p = d / "vfr_test.mp4"
    pts_ms = [i * 100 for i in range(10)] + [1000 + i * 33 for i in range(30)]
    expected_ts = [ms / 1000.0 for ms in pts_ms]

    with av.open(str(p), mode="w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.codec_context.width = 160
        stream.codec_context.height = 120
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.time_base = Fraction(1, 1000)

        for idx, ms in enumerate(pts_ms):
            img = np.full((120, 160, 3), (idx * 6) % 255, dtype=np.uint8)
            img[:, :40, 0] = 200
            fr = av.VideoFrame.from_ndarray(img, format="rgb24")
            fr.pts = ms
            fr.time_base = Fraction(1, 1000)
            for pkt in stream.encode(fr):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    return p, expected_ts


@pytest.fixture(scope="session")
def multi_container_videos(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Generate short valid videos across MP4, MOV, AVI, MKV, and WEBM."""
    d = tmp_path_factory.mktemp("containers")
    specs = {
        "mp4": ("clip.mp4", "libx264"),
        "mov": ("clip.mov", "libx264"),
        "avi": ("clip.avi", "mpeg4"),
        "mkv": ("clip.mkv", "libx264"),
        "webm": ("clip.webm", "libvpx"),
    }
    paths: dict[str, Path] = {}
    for ext, (fname, codec) in specs.items():
        p = d / fname
        with av.open(str(p), mode="w") as container:
            stream = container.add_stream(codec, rate=15)
            stream.codec_context.width = 160
            stream.codec_context.height = 120
            stream.codec_context.pix_fmt = "yuv420p"
            for i in range(15):
                img = np.full((120, 160, 3), (i * 15) % 240, dtype=np.uint8)
                fr = av.VideoFrame.from_ndarray(img, format="rgb24")
                fr.pts = i
                for pkt in stream.encode(fr):
                    container.mux(pkt)
            for pkt in stream.encode():
                container.mux(pkt)
        paths[ext] = p
    return paths


@pytest.fixture(scope="session")
def real_sample_videos() -> dict[str, Path]:
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "samples"
    out: dict[str, Path] = {}
    for name in ("flower.mp4", "flower.webm"):
        p = root / name
        if p.exists():
            out[name] = p
    return out
