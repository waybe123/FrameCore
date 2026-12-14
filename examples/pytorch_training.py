"""Optional PyTorch streaming DataLoader example with source-group split."""

from __future__ import annotations

import sys
from pathlib import Path

from framecore import scan_video_directory
from framecore.pytorch import FrameCoreIterableDataset, create_dataloader


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python pytorch_training.py <video_directory>")
        raise SystemExit(1)

    videos = scan_video_directory(Path(sys.argv[1]))
    dataset = FrameCoreIterableDataset(
        videos,
        fps=2.0,
        resize=(224, 224),
        keep_aspect=True,
        normalize=True,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    loader = create_dataloader(dataset, batch_size=8, num_workers=2)
    for batch_idx, (tensors, meta) in enumerate(loader):
        print(f"Batch {batch_idx}: shape={tuple(tensors.shape)}, videos={set(meta['source_video_id'])}")
        if batch_idx >= 2:
            break


if __name__ == "__main__":
    main()
