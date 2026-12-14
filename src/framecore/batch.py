"""Memory-aware, fault-tolerant batch video processing engine."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any

import psutil

from .export import DatasetExporter
from .pipeline import FramePipeline
from .reader import BackendName, HWAccelName, VideoReader
from .security import SUPPORTED_VIDEO_EXTENSIONS, SecurityConfig, validate_output_directory
from .types import BatchItemResult, BatchResult


class CancellationToken:
    """Thread-safe cooperative cancellation token for batch operations."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


def scan_video_directory(
    directory: str | os.PathLike[str],
    *,
    recursive: bool = True,
    extensions: frozenset[str] = SUPPORTED_VIDEO_EXTENSIONS,
) -> list[Path]:
    """Scan a directory for supported video files, sorted deterministically."""
    root = Path(directory).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise NotADirectoryError(f"Not a valid directory: {root}")
    iterator = root.rglob("*") if recursive else root.glob("*")
    exts = {e.lower() for e in extensions}
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in exts]
    files.sort()
    return files


class BatchProcessor:
    """Process multiple video files concurrently with bounded memory and fault isolation."""

    def __init__(
        self,
        *,
        max_workers: int = 2,
        timeout_seconds: float | None = 120.0,
        max_memory_percent: float = 88.0,
        backend: BackendName = "auto",
        hwaccel: HWAccelName = "none",
        security: SecurityConfig | None = None,
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self.timeout_seconds = timeout_seconds
        self.max_memory_percent = float(max_memory_percent)
        self.backend: BackendName = backend
        self.hwaccel: HWAccelName = hwaccel
        self.security = security or SecurityConfig()

    def _wait_for_memory_headroom(self, token: CancellationToken | None) -> None:
        """Throttle submission briefly if system RAM pressure exceeds threshold."""
        waited = 0.0
        while psutil.virtual_memory().percent >= self.max_memory_percent and waited < 5.0:
            if token and token.is_cancelled:
                return
            time.sleep(0.1)
            waited += 0.1

    def _default_worker(
        self,
        video_path: Path,
        output_dir: Path | None,
        *,
        fps: float | None,
        every_n: int | None,
        resize_width: int | None,
        image_format: str,
        pipeline_fn: Callable[[VideoReader], FramePipeline] | None,
        token: CancellationToken | None,
    ) -> BatchItemResult:
        t0 = time.perf_counter()
        vid_out: Path | None = None
        if token and token.is_cancelled:
            return BatchItemResult(
                path=str(video_path),
                source_video_id="",
                status="cancelled",
                frames_processed=0,
                duration_seconds=0.0,
            )

        try:
            with VideoReader(
                video_path,
                backend=self.backend,
                hwaccel=self.hwaccel,
                security=self.security,
            ) as reader:
                meta = reader.metadata
                if pipeline_fn is not None:
                    pipe = pipeline_fn(reader)
                else:
                    pipe = FramePipeline(reader)
                    if fps is not None:
                        pipe = pipe.sample(fps=fps)
                    elif every_n is not None and every_n > 1:
                        pipe = pipe.sample(every_n=every_n)
                    if resize_width is not None:
                        pipe = pipe.resize(width=resize_width)

                if output_dir is not None:
                    vid_out = output_dir / f"{video_path.stem}_{meta.source_video_id}"
                    vid_out.mkdir(parents=True, exist_ok=True)
                    DatasetExporter.export_metadata(meta, vid_out / "video_metadata.json")

                    def _guarded_frames():
                        for fr in pipe:
                            if token and token.is_cancelled:
                                break
                            yield fr

                    exp = DatasetExporter.export_frames(
                        _guarded_frames(),
                        vid_out,
                        image_format=image_format,  # type: ignore[arg-type]
                    )
                    count = int(exp["frames_exported"])
                else:
                    count = 0
                    for _ in pipe:
                        if token and token.is_cancelled:
                            break
                        count += 1

                status = "cancelled" if (token and token.is_cancelled) else "success"
                return BatchItemResult(
                    path=str(video_path),
                    source_video_id=meta.source_video_id,
                    status=status,
                    frames_processed=count,
                    duration_seconds=round(time.perf_counter() - t0, 4),
                    output_dir=str(vid_out) if vid_out else None,
                    metadata={
                        "codec": meta.codec,
                        "width": meta.width,
                        "height": meta.height,
                        "fps": meta.fps,
                        "duration": meta.duration,
                    },
                )
        except Exception as exc:
            return BatchItemResult(
                path=str(video_path),
                source_video_id="",
                status="failed",
                frames_processed=0,
                duration_seconds=round(time.perf_counter() - t0, 4),
                output_dir=str(vid_out) if vid_out else None,
                error=f"{type(exc).__name__}: {exc}",
            )

    def process_directory(
        self,
        input_dir: str | os.PathLike[str],
        *,
        output_dir: str | os.PathLike[str] | None = None,
        recursive: bool = True,
        fps: float | None = 1.0,
        every_n: int | None = None,
        resize_width: int | None = None,
        image_format: str = "jpg",
        pipeline_fn: Callable[[VideoReader], FramePipeline] | None = None,
        cancellation_token: CancellationToken | None = None,
        on_progress: Callable[[int, int, BatchItemResult], None] | None = None,
    ) -> BatchResult:
        """Scan ``input_dir`` and process all videos found."""
        videos = scan_video_directory(input_dir, recursive=recursive)
        return self.process_files(
            videos,
            output_dir=output_dir,
            fps=fps,
            every_n=every_n,
            resize_width=resize_width,
            image_format=image_format,
            pipeline_fn=pipeline_fn,
            cancellation_token=cancellation_token,
            on_progress=on_progress,
        )

    def process_files(
        self,
        video_paths: Sequence[str | os.PathLike[str]],
        *,
        output_dir: str | os.PathLike[str] | None = None,
        fps: float | None = 1.0,
        every_n: int | None = None,
        resize_width: int | None = None,
        image_format: str = "jpg",
        pipeline_fn: Callable[[VideoReader], FramePipeline] | None = None,
        cancellation_token: CancellationToken | None = None,
        on_progress: Callable[[int, int, BatchItemResult], None] | None = None,
    ) -> BatchResult:
        """Process a list of video files with bounded inflight tasks and per-file timeouts."""
        t_start = time.perf_counter()
        out_root = validate_output_directory(output_dir) if output_dir is not None else None
        paths = [Path(p) for p in video_paths]
        total = len(paths)
        results: list[BatchItemResult] = []
        token = cancellation_token

        if total == 0:
            return BatchResult(0, 0, 0, 0, 0, 0, 0.0, ())

        # Bounded submission window avoids creating unbounded queues in memory
        max_inflight = self.max_workers * 2
        idx = 0
        inflight: dict[Future[BatchItemResult], tuple[Path, float]] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            while idx < total or inflight:
                while idx < total and len(inflight) < max_inflight:
                    if token and token.is_cancelled:
                        break
                    self._wait_for_memory_headroom(token)
                    vp = paths[idx]
                    idx += 1
                    fut = pool.submit(
                        self._default_worker,
                        vp,
                        out_root,
                        fps=fps,
                        every_n=every_n,
                        resize_width=resize_width,
                        image_format=image_format,
                        pipeline_fn=pipeline_fn,
                        token=token,
                    )
                    inflight[fut] = (vp, time.monotonic())

                if token and token.is_cancelled:
                    # Drain already submitted futures without waiting indefinitely
                    for pending_fut, (vp, _) in list(inflight.items()):
                        if pending_fut.done():
                            res = pending_fut.result()
                        else:
                            pending_fut.cancel()
                            res = BatchItemResult(
                                path=str(vp),
                                source_video_id="",
                                status="cancelled",
                                frames_processed=0,
                                duration_seconds=0.0,
                            )
                        results.append(res)
                        if on_progress:
                            on_progress(len(results), total, res)
                    inflight.clear()
                    while idx < total:
                        vp = paths[idx]
                        idx += 1
                        res = BatchItemResult(
                            path=str(vp),
                            source_video_id="",
                            status="cancelled",
                            frames_processed=0,
                            duration_seconds=0.0,
                        )
                        results.append(res)
                        if on_progress:
                            on_progress(len(results), total, res)
                    break

                if not inflight:
                    continue

                done, _ = wait(inflight.keys(), timeout=0.25, return_when=FIRST_COMPLETED)
                now = time.monotonic()

                for fut in done:
                    vp, started = inflight.pop(fut)
                    try:
                        res = fut.result(timeout=0)
                    except FuturesTimeoutError:
                        res = BatchItemResult(
                            path=str(vp),
                            source_video_id="",
                            status="timeout",
                            frames_processed=0,
                            duration_seconds=round(now - started, 4),
                            error=f"Exceeded timeout of {self.timeout_seconds}s",
                        )
                    except Exception as exc:
                        res = BatchItemResult(
                            path=str(vp),
                            source_video_id="",
                            status="failed",
                            frames_processed=0,
                            duration_seconds=round(now - started, 4),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    results.append(res)
                    if on_progress:
                        on_progress(len(results), total, res)

                # Enforce per-video timeout on still-running tasks
                if self.timeout_seconds is not None:
                    for fut, (vp, started) in list(inflight.items()):
                        if now - started >= self.timeout_seconds:
                            inflight.pop(fut)
                            fut.cancel()
                            res = BatchItemResult(
                                path=str(vp),
                                source_video_id="",
                                status="timeout",
                                frames_processed=0,
                                duration_seconds=round(now - started, 4),
                                error=f"Processing timed out after {self.timeout_seconds}s",
                            )
                            results.append(res)
                            if on_progress:
                                on_progress(len(results), total, res)

        succeeded = sum(1 for r in results if r.status == "success")
        failed = sum(1 for r in results if r.status == "failed")
        timed_out = sum(1 for r in results if r.status == "timeout")
        cancelled = sum(1 for r in results if r.status == "cancelled")
        total_frames = sum(r.frames_processed for r in results)

        batch_res = BatchResult(
            total_videos=total,
            succeeded=succeeded,
            failed=failed,
            timed_out=timed_out,
            cancelled=cancelled,
            total_frames_processed=total_frames,
            elapsed_seconds=round(time.perf_counter() - t_start, 4),
            items=tuple(results),
        )
        if out_root is not None:
            summary_payload: dict[str, Any] = {
                "total_videos": batch_res.total_videos,
                "succeeded": batch_res.succeeded,
                "failed": batch_res.failed,
                "timed_out": batch_res.timed_out,
                "cancelled": batch_res.cancelled,
                "total_frames_processed": batch_res.total_frames_processed,
                "elapsed_seconds": batch_res.elapsed_seconds,
                "items": [
                    {
                        "path": it.path,
                        "source_video_id": it.source_video_id,
                        "status": it.status,
                        "frames_processed": it.frames_processed,
                        "duration_seconds": it.duration_seconds,
                        "output_dir": it.output_dir,
                        "error": it.error,
                    }
                    for it in batch_res.items
                ],
            }
            DatasetExporter.export_summary(summary_payload, out_root / "batch_summary.json")
        return batch_res
