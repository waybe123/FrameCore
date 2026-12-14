"""Optional PyTorch IterableDataset and DataLoader integration for FrameCore."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .pipeline import FramePipeline
from .reader import BackendName, HWAccelName, VideoReader
from .types import Frame

try:
    import torch
    from torch.utils.data import DataLoader, IterableDataset, get_worker_info

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - tested when torch missing
    TORCH_AVAILABLE = False
    torch = None  # type: ignore[assignment]
    IterableDataset = object  # type: ignore[misc, assignment]


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for framecore.pytorch. Install with: pip install framecore[torch]"
        )


def frame_to_tensor(
    frame: Frame,
    *,
    channels_first: bool = True,
    normalize: bool = True,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
) -> Any:
    """Convert a Frame's NumPy array into a PyTorch tensor."""
    _require_torch()
    arr = frame.data
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if normalize:
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=torch.float32) / 255.0
    else:
        t = torch.from_numpy(np.ascontiguousarray(arr))
    if channels_first:
        t = t.permute(2, 0, 1).contiguous()
    if normalize and (mean is not None or std is not None):
        if not channels_first:
            raise ValueError("mean/std normalization expects channels_first=True (CHW).")
        if mean is not None:
            m = torch.tensor(mean, dtype=t.dtype).view(-1, 1, 1)
            t = t - m
        if std is not None:
            s = torch.tensor(std, dtype=t.dtype).view(-1, 1, 1)
            t = t / s
    return t


class FrameCoreIterableDataset(IterableDataset):  # type: ignore[misc]
    """Streaming, worker-sharded PyTorch IterableDataset backed by FrameCore.

    Never loads full video files into memory. When used with ``DataLoader(num_workers > 0)``,
    video files are partitioned deterministically across workers so workers do not
    redundantly decode the same video files.
    """

    def __init__(
        self,
        video_paths: Sequence[str | os.PathLike[str]],
        *,
        fps: float | None = None,
        every_n: int | None = None,
        resize: tuple[int, int] | None = None,
        keep_aspect: bool = True,
        normalize: bool = True,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        channels_first: bool = True,
        backend: BackendName = "auto",
        hwaccel: HWAccelName = "none",
        pipeline_builder: Callable[[VideoReader], FramePipeline] | None = None,
        return_metadata: bool = True,
    ) -> None:
        _require_torch()
        self.video_paths = [Path(p) for p in video_paths]
        self.fps = fps
        self.every_n = every_n
        self.resize = resize
        self.keep_aspect = keep_aspect
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.channels_first = channels_first
        self.backend: BackendName = backend
        self.hwaccel: HWAccelName = hwaccel
        self.pipeline_builder = pipeline_builder
        self.return_metadata = return_metadata

    def _worker_shard_paths(self) -> list[Path]:
        info = get_worker_info()
        if info is None:
            return self.video_paths
        # Deterministic strided shard assignment across DataLoader workers
        return [p for idx, p in enumerate(self.video_paths) if idx % info.num_workers == info.id]

    def __iter__(self) -> Iterator[Any]:
        paths = self._worker_shard_paths()
        for path in paths:
            with VideoReader(path, backend=self.backend, hwaccel=self.hwaccel) as reader:
                if self.pipeline_builder is not None:
                    pipe = self.pipeline_builder(reader)
                else:
                    pipe = FramePipeline(reader)
                    if self.every_n is not None and self.every_n > 1:
                        pipe = pipe.sample(every_n=self.every_n)
                    elif self.fps is not None:
                        pipe = pipe.sample(fps=self.fps)
                    if self.resize is not None:
                        w, h = self.resize
                        if self.keep_aspect:
                            pipe = pipe.letterbox(w, h)
                        else:
                            pipe = pipe.resize(width=w, height=h, keep_aspect=False)

                for frame in pipe:
                    tensor = frame_to_tensor(
                        frame,
                        channels_first=self.channels_first,
                        normalize=self.normalize,
                        mean=self.mean,
                        std=self.std,
                    )
                    if self.return_metadata:
                        yield tensor, {
                            "source_video_id": frame.metadata.source_video_id,
                            "frame_index": -1 if frame.frame_index is None else frame.frame_index,
                            "timestamp": frame.timestamp,
                        }
                    else:
                        yield tensor


def create_dataloader(
    dataset: FrameCoreIterableDataset,
    *,
    batch_size: int = 8,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Any:
    """Create a PyTorch DataLoader configured for streaming video frame tensors."""
    _require_torch()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
