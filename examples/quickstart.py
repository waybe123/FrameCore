"""Quickstart SDK example: temporal sampling, quality filtering, deduplication, and export."""

from __future__ import annotations

import sys
from pathlib import Path

from framecore import (
    DatasetExporter,
    FramePipeline,
    MotionAnalyzer,
    SceneDetector,
    VideoReader,
)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python quickstart.py <video_path> [output_dir]")
        raise SystemExit(1)

    video_path = Path(sys.argv[1])
    output_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("framecore_output")

    with VideoReader(video_path, backend="auto", hwaccel="auto") as reader:
        print("Video Metadata:", reader.metadata)

        # 1. Streamed pipeline: sample at 2 FPS, resize keeping aspect ratio, drop blurry/duplicate frames
        pipeline = (
            FramePipeline(reader)
            .sample(fps=2.0)
            .resize(width=512)
            .filter_blur(min_sharpness=40.0)
            .deduplicate(method="dhash", threshold=0.92)
        )
        export_info = DatasetExporter.export_frames(pipeline, output_dir, image_format="jpg")
        print(f"Exported {export_info['frames_exported']} frames to {export_info['frames_dir']}")

        # 2. Scene detection
        scenes = SceneDetector(method="histogram", threshold=0.35).detect(reader)
        DatasetExporter.export_scenes(scenes, output_dir / "scenes.json")
        print(f"Detected {len(scenes)} scenes")

        # 3. Motion analysis (pixel displacement)
        motion = MotionAnalyzer(method="dense_flow").analyze(reader, sample_every_n=3)
        DatasetExporter.export_motion(motion, output_dir / "motion.csv", fmt="csv")
        print(f"Mean optical flow magnitude: {motion.mean_magnitude:.3f} px/frame")


if __name__ == "__main__":
    main()
