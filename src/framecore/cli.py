"""Command-line interface for FrameCore."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ._version import __version__
from .batch import BatchProcessor
from .benchmark_suite import format_benchmark_report, run_benchmark_suite
from .duplicates import DuplicateDetector
from .exceptions import FrameCoreError
from .export import DatasetExporter
from .hardware import get_hardware_summary
from .motion import MotionAnalyzer
from .pipeline import FramePipeline
from .quality import QualityAnalyzer, QualityThresholds
from .reader import VideoReader
from .scenes import SceneDetector


def _parse_size(raw: str | None) -> tuple[int | None, int | None]:
    if not raw:
        return None, None
    text = raw.lower().strip()
    if "x" in text:
        w_s, h_s = text.split("x", 1)
        return (int(w_s) if w_s else None, int(h_s) if h_s else None)
    return int(text), None


def _emit_json(data: Any, output: str | None) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if output:
        p = Path(output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    else:
        print(text)


def _cmd_inspect(args: argparse.Namespace) -> int:
    with VideoReader(args.video, backend=args.backend, hwaccel=args.hwaccel) as reader:
        payload = {
            "metadata": asdict(reader.metadata),
            "hardware": get_hardware_summary(),
        }
    if args.format == "json" or args.output:
        _emit_json(payload, args.output)
    else:
        m = payload["metadata"]
        print(f"File: {m['path']}")
        print(f"Source ID: {m['source_video_id']}")
        print(f"Format: {m['container_format']} | Codec: {m['codec']} | Backend: {m['backend']}")
        print(f"Resolution: {m['width']}x{m['height']} | FPS: {m['fps']} | VFR: {m['is_vfr']}")
        print(f"Duration: {m['duration']}s | Frames: {m['frame_count']}")
        print(f"HWAccel: {m['hwaccel']} (active={m['is_hwaccel_active']})")
        print(f"Audio streams: {len(m['audio_streams'])}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    w, h = _parse_size(args.resize)
    with VideoReader(args.video, backend=args.backend, hwaccel=args.hwaccel) as reader:
        pipe = FramePipeline(reader)
        if args.method != "all" or args.fps or args.every_n or args.interval or args.count:
            pipe = pipe.sample(
                method=None if args.method == "auto" else args.method,
                fps=args.fps,
                every_n=args.every_n,
                interval=args.interval,
                count=args.count,
            )
        if w is not None or h is not None:
            pipe = pipe.resize(width=w, height=h)
        if args.min_sharpness is not None:
            pipe = pipe.filter_blur(min_sharpness=args.min_sharpness)
        if args.dedup:
            pipe = pipe.deduplicate()

        exp = DatasetExporter.export_frames(
            pipe,
            args.output_dir,
            image_format=args.image_format,
        )
        DatasetExporter.export_metadata(reader.metadata, Path(args.output_dir) / "video_metadata.json")
    summary = {
        "frames_exported": exp["frames_exported"],
        "frames_dir": exp["frames_dir"],
        "manifest_path": exp["manifest_path"],
    }
    _emit_json(summary, args.output)
    return 0


def _cmd_scenes(args: argparse.Namespace) -> int:
    with VideoReader(args.video, backend=args.backend) as reader:
        detector = SceneDetector(
            method=args.method,
            threshold=args.threshold,
            min_scene_duration=args.min_duration,
        )
        scenes = detector.detect(reader)
    if args.output:
        DatasetExporter.export_scenes(scenes, args.output, fmt=args.format)
    elif args.format == "csv":
        import csv
        import io

        buf = io.StringIO()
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
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for s in scenes:
            writer.writerow({k: getattr(s, k) for k in fields})
        print(buf.getvalue().strip())
    else:
        _emit_json([{k: v for k, v in asdict(s).items() if k != "representative_frame"} for s in scenes], None)
    return 0


def _cmd_motion(args: argparse.Namespace) -> int:
    with VideoReader(args.video, backend=args.backend) as reader:
        analyzer = MotionAnalyzer(method=args.method)
        stats = analyzer.analyze(reader, sample_every_n=args.every_n)
    if args.output:
        DatasetExporter.export_motion(stats, args.output, fmt=args.format)
    elif args.format == "csv":
        import csv
        import io

        buf = io.StringIO()
        fields = [
            "frame_index",
            "timestamp",
            "mean_magnitude",
            "median_magnitude",
            "max_magnitude",
            "p95_magnitude",
            "active_ratio",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for f in stats.per_frame:
            writer.writerow(asdict(f))
        print(buf.getvalue().strip())
    else:
        _emit_json(asdict(stats), None)
    return 0


def _cmd_quality(args: argparse.Namespace) -> int:
    thresholds = QualityThresholds(min_sharpness=args.min_sharpness)
    with VideoReader(args.video, backend=args.backend) as reader:
        analyzer = QualityAnalyzer(thresholds)
        metrics = analyzer.analyze(reader, sample_every_n=args.every_n)
    if args.output:
        DatasetExporter.export_quality(metrics, args.output, fmt=args.format)
    elif args.format == "csv":
        import csv
        import io

        buf = io.StringIO()
        rows = [asdict(m) for m in metrics]
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(buf.getvalue().strip())
    else:
        _emit_json({"summary": QualityAnalyzer.summarize(metrics), "frames": [asdict(m) for m in metrics]}, None)
    return 0


def _cmd_deduplicate(args: argparse.Namespace) -> int:
    with VideoReader(args.video, backend=args.backend) as reader:
        pipe = FramePipeline(reader)
        if args.every_n > 1:
            pipe = pipe.sample(every_n=args.every_n)
        detector = DuplicateDetector(
            method=args.method,
            similarity_threshold=args.threshold,
            window_size=args.window,
        )
        groups = detector.detect(pipe)
    if args.output:
        DatasetExporter.export_duplicates(groups, args.output, fmt=args.format)
    elif args.format == "csv":
        import csv
        import io

        buf = io.StringIO()
        fields = [
            "group_id",
            "method",
            "representative_index",
            "representative_timestamp",
            "member_indices",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for g in groups:
            writer.writerow(
                {
                    "group_id": g.group_id,
                    "method": g.method,
                    "representative_index": g.representative_index,
                    "representative_timestamp": g.representative_timestamp,
                    "member_indices": ";".join(map(str, g.member_indices)),
                }
            )
        print(buf.getvalue().strip())
    else:
        _emit_json([asdict(g) for g in groups], None)
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    w, _ = _parse_size(args.resize)
    proc = BatchProcessor(
        max_workers=args.workers,
        timeout_seconds=args.timeout,
        backend=args.backend,
    )
    res = proc.process_directory(
        args.input_dir,
        output_dir=args.output_dir,
        fps=args.fps,
        every_n=args.every_n,
        resize_width=w,
        image_format=args.image_format,
    )
    payload = asdict(res)
    if args.format == "csv" and args.output:
        import csv

        rows = [asdict(it) for it in res.items]
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="") as fh:
            if rows:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    else:
        _emit_json(payload, args.output)
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    real_paths = [Path(p) for p in args.videos] if args.videos else None
    report = run_benchmark_suite(real_paths, quick=args.quick)
    if args.format == "json" or args.output:
        _emit_json(report, args.output)
    else:
        print(format_benchmark_report(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="framecore",
        description="FrameCore: lightweight video processing SDK and CLI for computer vision pipelines.",
    )
    parser.add_argument("--version", action="version", version=f"framecore {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Inspect video container, stream, and hardware metadata.")
    p_inspect.add_argument("video", help="Path to video file.")
    p_inspect.add_argument("--backend", default="auto", choices=["auto", "pyav", "opencv"])
    p_inspect.add_argument("--hwaccel", default="none", choices=["none", "auto", "cuda", "d3d11va", "qsv"])
    p_inspect.add_argument("--format", default="json", choices=["json", "text"])
    p_inspect.add_argument("--output", "-o", default=None)
    p_inspect.set_defaults(func=_cmd_inspect)

    # extract
    p_ext = sub.add_parser("extract", help="Sample, transform, filter, and export video frames.")
    p_ext.add_argument("video", help="Path to video file.")
    p_ext.add_argument("--output-dir", "-d", required=True, help="Directory for extracted frames and manifest.")
    p_ext.add_argument("--backend", default="auto", choices=["auto", "pyav", "opencv"])
    p_ext.add_argument("--hwaccel", default="none", choices=["none", "auto", "cuda", "d3d11va", "qsv"])
    p_ext.add_argument(
        "--method",
        default="auto",
        choices=["auto", "all", "every_n", "interval", "fps", "uniform", "random", "keyframe", "scene", "motion"],
    )
    p_ext.add_argument("--fps", type=float, default=None)
    p_ext.add_argument("--every-n", type=int, default=None)
    p_ext.add_argument("--interval", type=float, default=None)
    p_ext.add_argument("--count", type=int, default=None)
    p_ext.add_argument("--image-format", default="jpg", choices=["jpg", "png"])
    p_ext.add_argument("--resize", default=None, help="Target size like 512 or 640x360.")
    p_ext.add_argument("--min-sharpness", type=float, default=None)
    p_ext.add_argument("--dedup", action="store_true")
    p_ext.add_argument("--output", "-o", default=None)
    p_ext.set_defaults(func=_cmd_extract)

    # scenes
    p_sc = sub.add_parser("scenes", help="Detect shot boundaries in a video.")
    p_sc.add_argument("video", help="Path to video file.")
    p_sc.add_argument("--backend", default="auto", choices=["auto", "pyav", "opencv"])
    p_sc.add_argument("--method", default="histogram", choices=["histogram", "frame_diff", "content", "adaptive"])
    p_sc.add_argument("--threshold", type=float, default=None)
    p_sc.add_argument("--min-duration", type=float, default=0.5)
    p_sc.add_argument("--format", default="json", choices=["json", "csv"])
    p_sc.add_argument("--output", "-o", default=None)
    p_sc.set_defaults(func=_cmd_scenes)

    # motion
    p_mot = sub.add_parser("motion", help="Analyze frame-to-frame motion and optical flow.")
    p_mot.add_argument("video", help="Path to video file.")
    p_mot.add_argument("--backend", default="auto", choices=["auto", "pyav", "opencv"])
    p_mot.add_argument("--method", default="dense_flow", choices=["frame_diff", "dense_flow", "sparse_flow"])
    p_mot.add_argument("--every-n", type=int, default=1)
    p_mot.add_argument("--format", default="json", choices=["json", "csv"])
    p_mot.add_argument("--output", "-o", default=None)
    p_mot.set_defaults(func=_cmd_motion)

    # quality
    p_qual = sub.add_parser("quality", help="Assess per-frame heuristic video quality metrics.")
    p_qual.add_argument("video", help="Path to video file.")
    p_qual.add_argument("--backend", default="auto", choices=["auto", "pyav", "opencv"])
    p_qual.add_argument("--every-n", type=int, default=1)
    p_qual.add_argument("--min-sharpness", type=float, default=50.0)
    p_qual.add_argument("--format", default="json", choices=["json", "csv"])
    p_qual.add_argument("--output", "-o", default=None)
    p_qual.set_defaults(func=_cmd_quality)

    # deduplicate
    p_dup = sub.add_parser("deduplicate", help="Detect exact or near-duplicate frames (non-destructive).")
    p_dup.add_argument("video", help="Path to video file.")
    p_dup.add_argument("--backend", default="auto", choices=["auto", "pyav", "opencv"])
    p_dup.add_argument("--method", default="dhash", choices=["exact", "dhash", "phash", "ssim"])
    p_dup.add_argument("--threshold", type=float, default=0.92)
    p_dup.add_argument("--window", type=int, default=60)
    p_dup.add_argument("--every-n", type=int, default=1)
    p_dup.add_argument("--format", default="json", choices=["json", "csv"])
    p_dup.add_argument("--output", "-o", default=None)
    p_dup.set_defaults(func=_cmd_deduplicate)

    # batch
    p_bat = sub.add_parser("batch", help="Batch-process a directory of video files.")
    p_bat.add_argument("input_dir", help="Directory containing videos.")
    p_bat.add_argument("--output-dir", "-d", required=True, help="Output root directory.")
    p_bat.add_argument("--backend", default="auto", choices=["auto", "pyav", "opencv"])
    p_bat.add_argument("--workers", type=int, default=2)
    p_bat.add_argument("--timeout", type=float, default=120.0)
    p_bat.add_argument("--fps", type=float, default=1.0)
    p_bat.add_argument("--every-n", type=int, default=None)
    p_bat.add_argument("--resize", default=None)
    p_bat.add_argument("--image-format", default="jpg", choices=["jpg", "png"])
    p_bat.add_argument("--format", default="json", choices=["json", "csv"])
    p_bat.add_argument("--output", "-o", default=None)
    p_bat.set_defaults(func=_cmd_batch)

    # benchmark
    p_bmk = sub.add_parser("benchmark", help="Run synthetic ground-truth and throughput benchmarks.")
    p_bmk.add_argument("videos", nargs="*", help="Optional real video files to include.")
    p_bmk.add_argument("--quick", action="store_true", help="Skip optional NVDEC benchmark pass.")
    p_bmk.add_argument("--format", default="text", choices=["text", "json"])
    p_bmk.add_argument("--output", "-o", default=None)
    p_bmk.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FrameCoreError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
