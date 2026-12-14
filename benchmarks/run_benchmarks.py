"""Run FrameCore benchmark suite on synthetic ground-truth and real CC0 videos."""

from __future__ import annotations

import json
from pathlib import Path

from framecore.benchmark_suite import format_benchmark_report, run_benchmark_suite


def main() -> None:
    root = Path(__file__).resolve().parent
    samples_dir = root / "samples"
    real_videos = sorted(p for p in samples_dir.glob("*") if p.suffix.lower() in {".mp4", ".webm", ".mov", ".avi", ".mkv"})
    report = run_benchmark_suite(real_videos, quick=False)

    out_dir = root / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(format_benchmark_report(report))
    print(f"\nSaved full JSON benchmark report to: {json_path}")


if __name__ == "__main__":
    main()
