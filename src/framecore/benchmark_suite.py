"""Synthetic ground-truth video generator and reproducible benchmark suite."""

from __future__ import annotations

import os
import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from .duplicates import DuplicateDetector
from .freeze import FreezeDetector
from .hardware import detect_hardware, get_current_vram_used_mb
from .motion import MotionAnalyzer
from .pipeline import FramePipeline
from .quality import QualityAnalyzer
from .reader import VideoReader
from .scenes import SceneDetector


@dataclass(frozen=True, slots=True)
class SyntheticGroundTruth:
    """Ground-truth annotations for a controlled synthetic benchmark video."""

    path: str
    fps: float
    total_frames: int
    scene_cut_frames: tuple[int, ...]
    scene_cut_timestamps: tuple[float, ...]
    duplicate_groups: tuple[tuple[int, ...], ...]
    black_frame_ranges: tuple[tuple[int, int], ...]
    freeze_frame_ranges: tuple[tuple[int, int], ...]
    blur_frame_ranges: tuple[tuple[int, int], ...]
    brightness_shift_frames: tuple[int, ...]


def generate_synthetic_benchmark_video(
    output_path: str | os.PathLike[str],
    *,
    width: int = 640,
    height: int = 360,
    fps: float = 30.0,
    codec: str = "libx264",
    container_format: str | None = None,
) -> SyntheticGroundTruth:
    """Create a deterministic synthetic video with known cuts, motion, duplicates, black/freeze, blur, and brightness shifts."""
    import av

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)

    # Timeline (180 frames = 6.0s at 30 fps):
    # [0..39]   Scene 0: Blue textured background + moving bright rectangle (high sharpness)
    # [40..69]  Scene 1: Warm orange/red checkerboard + moving circle (cut at frame 40)
    # [70..79]  Scene 2 (black frames): pure black frames [70..79] (cut at frame 70)
    # [80..109] Scene 3: Green textured pattern + identical frozen frames [85..104] (cut at frame 80)
    #           (Note: frames 85..104 are exact pixel duplicates & frozen interval)
    # [110..139] Scene 4: High-contrast grid with controlled Gaussian blur on [120..134] (cut at frame 110)
    # [140..179] Scene 5: Purple pattern with bright exposure jump on [160..179] (cut at frame 140)
    total_frames = 180
    scene_cuts = (40, 70, 80, 110, 140)

    # Pre-generate base textures for deterministic sharpness
    tex0 = rng.integers(30, 80, (height, width, 3), dtype=np.uint8)
    tex0[..., 2] = np.clip(tex0[..., 2].astype(np.int32) + 110, 0, 255).astype(np.uint8)

    tex1 = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(0, height, 24):
        for x in range(0, width, 24):
            if ((x // 24) + (y // 24)) % 2 == 0:
                tex1[y : y + 24, x : x + 24] = (230, 110, 40)
            else:
                tex1[y : y + 24, x : x + 24] = (60, 20, 10)

    tex3 = rng.integers(20, 70, (height, width, 3), dtype=np.uint8)
    tex3[..., 1] = np.clip(tex3[..., 1].astype(np.int32) + 130, 0, 255).astype(np.uint8)
    cv2.putText(tex3, "STATIC SCENE", (80, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    tex4 = np.full((height, width, 3), 40, dtype=np.uint8)
    for x in range(0, width, 16):
        cv2.line(tex4, (x, 0), (x, height), (235, 235, 235), 2)
    for y in range(0, height, 16):
        cv2.line(tex4, (0, y), (width, y), (235, 235, 235), 2)

    tex5 = np.full((height, width, 3), (120, 40, 140), dtype=np.uint8)
    cv2.rectangle(tex5, (50, 50), (width - 50, height - 50), (220, 200, 60), 4)

    open_kwargs: dict[str, Any] = {"mode": "w"}
    if container_format:
        open_kwargs["format"] = container_format

    frozen_frame_cache: np.ndarray | None = None

    with av.open(str(out), **open_kwargs) as container:
        stream = container.add_stream(codec, rate=int(fps))
        stream.codec_context.width = width
        stream.codec_context.height = height
        stream.codec_context.pix_fmt = "yuv420p"

        for idx in range(total_frames):
            if idx < 40:
                img = tex0.copy()
                cx = int(40 + idx * 10) % (width - 80)
                cv2.rectangle(img, (cx, 120), (cx + 70, 210), (240, 240, 60), -1)
            elif idx < 70:
                img = tex1.copy()
                cx = int(60 + (idx - 40) * 12) % (width - 60)
                cv2.circle(img, (cx, height // 2), 45, (255, 255, 255), -1)
            elif idx < 80:
                img = np.zeros((height, width, 3), dtype=np.uint8)
            elif idx < 110:
                if idx < 85:
                    img = tex3.copy()
                    cv2.circle(img, (100 + (idx - 80) * 15, 90), 25, (255, 220, 40), -1)
                    frozen_frame_cache = None
                elif idx <= 104:
                    if frozen_frame_cache is None:
                        frozen_frame_cache = tex3.copy()
                        cv2.circle(frozen_frame_cache, (190, 90), 25, (255, 220, 40), -1)
                    img = frozen_frame_cache.copy()
                else:
                    img = tex3.copy()
                    cv2.circle(img, (220 + (idx - 104) * 18, 90), 25, (255, 220, 40), -1)
            elif idx < 140:
                img = tex4.copy()
                cx = int(50 + (idx - 110) * 10) % (width - 60)
                cv2.rectangle(img, (cx, 100), (cx + 60, 220), (40, 220, 220), -1)
                if 120 <= idx <= 134:
                    img = cv2.GaussianBlur(img, (25, 25), sigmaX=9.0)
            else:
                img = tex5.copy()
                cx = int(80 + (idx - 140) * 8) % (width - 80)
                cv2.circle(img, (cx, 180), 35, (60, 240, 120), -1)
                if idx >= 160:
                    img = np.clip(img.astype(np.int32) + 125, 0, 255).astype(np.uint8)

            av_frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            av_frame.pts = idx
            for pkt in stream.encode(av_frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    return SyntheticGroundTruth(
        path=str(out),
        fps=fps,
        total_frames=total_frames,
        scene_cut_frames=scene_cuts,
        scene_cut_timestamps=tuple(round(c / fps, 4) for c in scene_cuts),
        duplicate_groups=(tuple(range(70, 80)), tuple(range(85, 105))),
        black_frame_ranges=((70, 79),),
        freeze_frame_ranges=((85, 104),),
        blur_frame_ranges=((120, 134),),
        brightness_shift_frames=(160,),
    )


def _match_events_prf1(
    predicted: list[float],
    ground_truth: tuple[float, ...],
    tolerance_sec: float = 0.25,
) -> dict[str, float]:
    """Compute precision, recall, and F1 between predicted and ground-truth timestamps."""
    if not ground_truth and not predicted:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    matched_gt: set[int] = set()
    tp = 0
    for p in predicted:
        best_idx = None
        best_err = tolerance_sec + 1.0
        for gi, g in enumerate(ground_truth):
            if gi in matched_gt:
                continue
            err = abs(p - g)
            if err <= tolerance_sec and err < best_err:
                best_err = err
                best_idx = gi
        if best_idx is not None:
            matched_gt.add(best_idx)
            tp += 1
    fp = max(0, len(predicted) - tp)
    fn = max(0, len(ground_truth) - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _measure_decode(video_path: Path, backend: str, hwaccel: str = "none") -> dict[str, Any]:
    proc = psutil.Process()
    tracemalloc.start()
    rss_before = proc.memory_info().rss
    vram_samples: list[float] = []
    if hwaccel != "none":
        v0 = get_current_vram_used_mb()
        if v0 is not None:
            vram_samples.append(v0)

    t0 = time.perf_counter()
    frames = 0
    hw_active = False
    used_hw: str | None = None
    with VideoReader(video_path, backend=backend, hwaccel=hwaccel) as reader:  # type: ignore[arg-type]
        hw_active = reader.metadata.is_hwaccel_active
        used_hw = reader.metadata.hwaccel
        for idx, _fr in enumerate(reader):
            frames += 1
            if hwaccel != "none" and idx % 30 == 0:
                v = get_current_vram_used_mb()
                if v is not None:
                    vram_samples.append(v)
    elapsed = max(1e-6, time.perf_counter() - t0)
    rss_after = proc.memory_info().rss
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "backend": backend,
        "hwaccel_requested": hwaccel,
        "hwaccel_active": hw_active,
        "hwaccel_used": used_hw,
        "frames": frames,
        "duration_seconds": round(elapsed, 4),
        "throughput_fps": round(frames / elapsed, 2),
        "python_peak_mb": round(py_peak / (1024 * 1024), 2),
        "process_rss_mb": round(max(rss_before, rss_after) / (1024 * 1024), 2),
        "vram_peak_mb": round(max(vram_samples), 2) if vram_samples else None,
    }


def run_benchmark_suite(
    real_videos: list[Path] | None = None,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    """Run synthetic ground-truth accuracy tests and real decoding/pipeline throughput benchmarks."""
    hw = detect_hardware()
    results: dict[str, Any] = {
        "hardware": {
            "platform": hw.platform,
            "cpu_logical": hw.cpu_count_logical,
            "ram_total_mb": hw.ram_total_mb,
            "gpu_name": hw.gpu_name,
            "vram_total_mb": hw.vram_total_mb,
            "verified_hw_decoders": list(hw.verified_hw_decoders),
        },
        "synthetic_ground_truth": {},
        "decoding_comparison": [],
        "pipeline_throughput": [],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        synth_path = Path(tmpdir) / "synthetic_gt.mp4"
        gt = generate_synthetic_benchmark_video(synth_path)

        # 1. Scene detection precision/recall/F1 on synthetic GT
        with VideoReader(synth_path, backend="pyav") as reader:
            scenes = SceneDetector(method="histogram", threshold=0.35, min_scene_duration=0.25).detect(reader)
        # Skip scene 0 (starts at t=0.0); cuts are scenes[1:]
        pred_cuts = [s.start_timestamp for s in scenes[1:]]
        scene_prf = _match_events_prf1(pred_cuts, gt.scene_cut_timestamps, tolerance_sec=0.2)

        # 2. Duplicate detection precision/recall on synthetic GT (both SSIM & dHash)
        gt_dup_frames: set[int] = set()
        for grp in gt.duplicate_groups:
            # Exclude the first representative frame of each duplicate sequence from "duplicate" label
            gt_dup_frames.update(grp[1:])

        def _eval_dup(method_name: str, sim_th: float, h_size: int = 8) -> dict[str, Any]:
            with VideoReader(synth_path, backend="pyav") as reader:
                d_groups = DuplicateDetector(
                    method=method_name,  # type: ignore[arg-type]
                    similarity_threshold=sim_th,
                    window_size=30,
                    hash_size=h_size,
                ).detect(reader)
            pred_frames: set[int] = set()
            for grp in d_groups:
                pred_frames.update(grp.member_indices[1:])
            tp_v = len(pred_frames & gt_dup_frames)
            fp_v = len(pred_frames - gt_dup_frames)
            fn_v = len(gt_dup_frames - pred_frames)
            prec_v = tp_v / (tp_v + fp_v) if (tp_v + fp_v) > 0 else 0.0
            rec_v = tp_v / (tp_v + fn_v) if (tp_v + fn_v) > 0 else 0.0
            return {
                "method": method_name,
                "threshold": sim_th,
                "gt_duplicate_count": len(gt_dup_frames),
                "pred_duplicate_count": len(pred_frames),
                "tp": tp_v,
                "fp": fp_v,
                "fn": fn_v,
                "precision": round(prec_v, 4),
                "recall": round(rec_v, 4),
            }

        dup_ssim = _eval_dup("ssim", 0.99)
        dup_dhash = _eval_dup("dhash", 0.992, h_size=16)

        # 3. Black & Freeze detection
        with VideoReader(synth_path, backend="pyav") as reader:
            freezes = FreezeDetector(min_freeze_duration=0.3, min_static_duration=5.0).detect(reader)
        black_detected = any(f.kind == "black" and abs(f.start_frame - 70) <= 2 for f in freezes)
        freeze_detected = any(f.kind in ("frozen", "static") and abs(f.start_frame - 85) <= 2 for f in freezes)

        # 4. Blur detection & Quality metrics
        with VideoReader(synth_path, backend="pyav") as reader:
            q_metrics = QualityAnalyzer().analyze(reader)
        blur_sharp = [m.sharpness for m in q_metrics if 120 <= (m.frame_index or 0) <= 134]
        sharp_ref = [m.sharpness for m in q_metrics if 110 <= (m.frame_index or 0) <= 118]
        bright_after = [m.brightness for m in q_metrics if 160 <= (m.frame_index or 0) <= 179]
        bright_before = [m.brightness for m in q_metrics if 140 <= (m.frame_index or 0) <= 158]

        # 5. Motion analysis
        with VideoReader(synth_path, backend="pyav") as reader:
            motion_stats = MotionAnalyzer(method="dense_flow").analyze(reader, sample_every_n=2)

        results["synthetic_ground_truth"] = {
            "total_frames": gt.total_frames,
            "scene_detection": {
                "ground_truth_cuts": list(gt.scene_cut_timestamps),
                "predicted_cuts": pred_cuts,
                **scene_prf,
            },
            "duplicate_detection": dup_ssim,
            "duplicate_detection_dhash": dup_dhash,
            "black_frame_detected": black_detected,
            "freeze_interval_detected": freeze_detected,
            "blur_sharpness_drop": {
                "sharp_mean": round(float(np.mean(sharp_ref)), 2) if sharp_ref else 0.0,
                "blurred_mean": round(float(np.mean(blur_sharp)), 2) if blur_sharp else 0.0,
            },
            "brightness_shift": {
                "before_mean": round(float(np.mean(bright_before)), 2) if bright_before else 0.0,
                "after_mean": round(float(np.mean(bright_after)), 2) if bright_after else 0.0,
            },
            "motion_mean_magnitude": motion_stats.mean_magnitude,
        }

        bench_targets: list[tuple[str, Path]] = [("synthetic_gt.mp4", synth_path)]
        if real_videos:
            for rv in real_videos:
                if rv.exists():
                    bench_targets.append((rv.name, rv))

        for label, vpath in bench_targets:
            # OpenCV sequential
            results["decoding_comparison"].append({"video": label, **_measure_decode(vpath, "opencv", "none")})
            # PyAV CPU sequential
            results["decoding_comparison"].append({"video": label, **_measure_decode(vpath, "pyav", "none")})
            # PyAV NVDEC if supported on this codec (only h264/hevc/vp9/av1)
            if not quick and hw.recommended_hwaccel == "cuda":
                try:
                    results["decoding_comparison"].append(
                        {"video": label, **_measure_decode(vpath, "pyav", "cuda")}
                    )
                except Exception as exc:
                    results["decoding_comparison"].append(
                        {
                            "video": label,
                            "backend": "pyav",
                            "hwaccel_requested": "cuda",
                            "hwaccel_active": False,
                            "error": str(exc),
                        }
                    )

            # Full FrameCore pipeline throughput (sample every 2 + resize 512 + quality filter + dedup)
            with VideoReader(vpath, backend="pyav") as probe_reader:
                in_frames = probe_reader.metadata.frame_count or sum(1 for _ in probe_reader)
            proc = psutil.Process()
            tracemalloc.start()
            t0 = time.perf_counter()
            out_frames = 0
            with VideoReader(vpath, backend="pyav") as reader:
                pipe = (
                    FramePipeline(reader)
                    .sample(every_n=2)
                    .resize(width=512)
                    .filter_blur(min_sharpness=10.0)
                    .deduplicate(method="dhash", threshold=0.95)
                )
                for _ in pipe:
                    out_frames += 1
            elapsed = max(1e-6, time.perf_counter() - t0)
            _, py_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
            sampled_in = (in_frames + 1) // 2
            results["pipeline_throughput"].append(
                {
                    "video": label,
                    "frames_sampled": sampled_in,
                    "frames_output": out_frames,
                    "duration_seconds": round(elapsed, 4),
                    "sampled_fps": round(sampled_in / elapsed, 2),
                    "output_fps": round(out_frames / elapsed, 2),
                    "python_peak_mb": round(py_peak / (1024 * 1024), 2),
                    "process_rss_mb": rss_mb,
                }
            )

        if real_videos:
            real_analyses: list[dict[str, Any]] = []
            for rv in real_videos:
                if not rv.exists():
                    continue
                with VideoReader(rv, backend="pyav") as reader:
                    r_meta = reader.metadata
                    r_scenes = SceneDetector(method="histogram", threshold=0.35).detect(reader)
                    r_dups_dhash = DuplicateDetector(method="dhash", similarity_threshold=0.95).detect(reader)
                    r_dups_ssim = DuplicateDetector(method="ssim", similarity_threshold=0.98).detect(reader)
                    r_qual = QualityAnalyzer().analyze(reader, sample_every_n=5)
                    r_mot = MotionAnalyzer(method="dense_flow").analyze(reader, sample_every_n=5)
                real_analyses.append(
                    {
                        "video": rv.name,
                        "codec": r_meta.codec,
                        "resolution": f"{r_meta.width}x{r_meta.height}",
                        "duration_s": r_meta.duration,
                        "scenes_detected": len(r_scenes),
                        "duplicate_groups_dhash": len(r_dups_dhash),
                        "duplicate_groups_ssim": len(r_dups_ssim),
                        "quality_summary": QualityAnalyzer.summarize(r_qual),
                        "motion_mean_px": r_mot.mean_magnitude,
                        "motion_median_px": r_mot.median_magnitude,
                        "motion_p95_px": r_mot.p95_magnitude,
                    }
                )
            results["real_video_analyses"] = real_analyses

    return results


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Format benchmark JSON result as a concise human-readable report."""
    lines: list[str] = []
    hw = report["hardware"]
    lines.append(f"Platform: {hw['platform']} | CPUs: {hw['cpu_logical']} | RAM: {hw['ram_total_mb']} MB")
    lines.append(f"GPU: {hw['gpu_name']} ({hw['vram_total_mb']} MB) | Verified HW Decoders: {hw['verified_hw_decoders']}")
    gt = report["synthetic_ground_truth"]
    sc = gt["scene_detection"]
    dp = gt["duplicate_detection"]
    lines.append(
        f"Synthetic Scene Detection: P={sc['precision']} R={sc['recall']} F1={sc['f1']} (TP={sc['tp']} FP={sc['fp']} FN={sc['fn']})"
    )
    lines.append(
        f"Synthetic Duplicate Detection: P={dp['precision']} R={dp['recall']} (GT={dp['gt_duplicate_count']} Pred={dp['pred_duplicate_count']})"
    )
    lines.append(
        f"Black Detected={gt['black_frame_detected']} | Freeze Detected={gt['freeze_interval_detected']}"
    )
    lines.append("Decoding Throughput:")
    for d in report["decoding_comparison"]:
        if "error" in d:
            lines.append(f"  - {d['video']} [{d['backend']} hw={d['hwaccel_requested']}]: skipped ({d['error']})")
        else:
            lines.append(
                f"  - {d['video']} [{d['backend']} hw_active={d['hwaccel_active']}]: "
                f"{d['throughput_fps']} FPS ({d['frames']} frames in {d['duration_seconds']}s, RSS={d['process_rss_mb']} MB)"
            )
    return "\n".join(lines)
