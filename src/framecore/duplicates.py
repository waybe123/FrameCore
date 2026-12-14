"""Exact and near-duplicate frame detection with temporal window / hash indexing."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from ._cv_utils import frame_to_gray
from .reader import VideoReader
from .types import DuplicateGroup, Frame

DuplicateMethod = Literal["exact", "dhash", "phash", "ssim"]


def compute_exact_hash(frame: Frame) -> str:
    """Compute SHA-256 digest of raw frame pixel bytes and shape."""
    arr = np.ascontiguousarray(frame.data)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def compute_dhash(frame: Frame, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) as an integer bitmask."""
    gray = frame_to_gray(frame)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def compute_phash(frame: Frame, hash_size: int = 8) -> int:
    """Compute 64-bit DCT perceptual hash (pHash) as an integer bitmask."""
    gray = frame_to_gray(frame)
    img_size = hash_size * 4
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC component [0, 0] when computing median
    flat = dct_low.flatten()
    med = float(np.median(flat[1:]))
    bits = flat > med
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_similarity(h1: int, h2: int, bit_length: int = 64) -> float:
    """Normalized similarity in [0.0, 1.0] from Hamming distance of integer hashes."""
    dist = (h1 ^ h2).bit_count()
    return 1.0 - (dist / float(bit_length))


class DuplicateDetector:
    """Detect exact and near-duplicate frames without deleting original media.

    Uses hash-bucket indexing for ``exact`` and temporal sliding windows for
    ``dhash``, ``phash``, and ``ssim`` to avoid O(N^2) all-pairs comparisons.
    """

    def __init__(
        self,
        method: DuplicateMethod = "dhash",
        *,
        similarity_threshold: float = 0.92,
        window_size: int = 60,
        hash_size: int = 8,
        ssim_downscale_width: int = 128,
    ) -> None:
        self.method: DuplicateMethod = method
        self.similarity_threshold = float(similarity_threshold)
        self.window_size = max(1, int(window_size))
        self.hash_size = int(hash_size)
        self.ssim_downscale_width = max(32, int(ssim_downscale_width))

    def _signature(self, frame: Frame) -> str | int | np.ndarray:
        if self.method == "exact":
            return compute_exact_hash(frame)
        if self.method == "dhash":
            return compute_dhash(frame, self.hash_size)
        if self.method == "phash":
            return compute_phash(frame, self.hash_size)
        if self.method == "ssim":
            gray = frame_to_gray(frame)
            h, w = gray.shape[:2]
            if w > self.ssim_downscale_width:
                nh = max(16, int(round(h * (self.ssim_downscale_width / w))))
                gray = cv2.resize(gray, (self.ssim_downscale_width, nh), interpolation=cv2.INTER_AREA)
            return gray
        raise ValueError(f"Unsupported duplicate detection method: {self.method}")

    def _similarity(self, sig_a: str | int | np.ndarray, sig_b: str | int | np.ndarray) -> float:
        if self.method == "exact":
            return 1.0 if sig_a == sig_b else 0.0
        if self.method in ("dhash", "phash"):
            return hamming_similarity(int(sig_a), int(sig_b), self.hash_size * self.hash_size)
        # ssim
        arr_a = np.asarray(sig_a)
        arr_b = np.asarray(sig_b)
        if arr_a.shape != arr_b.shape:
            return 0.0
        return float(ssim(arr_a, arr_b, data_range=255))

    def detect(
        self,
        source: VideoReader | Iterable[Frame],
    ) -> list[DuplicateGroup]:
        """Group duplicate and near-duplicate frames; returns groups with >= 2 members."""
        iterator = source.iter_frames() if isinstance(source, VideoReader) else iter(source)

        if self.method == "exact":
            buckets: dict[str, list[tuple[int, float]]] = defaultdict(list)
            for seq_idx, frame in enumerate(iterator):
                idx = frame.frame_index if frame.frame_index is not None else seq_idx
                sig = str(self._signature(frame))
                buckets[sig].append((idx, frame.timestamp))

            groups: list[DuplicateGroup] = []
            gid = 0
            for members in buckets.values():
                if len(members) >= 2:
                    rep_idx, rep_ts = members[0]
                    groups.append(
                        DuplicateGroup(
                            group_id=gid,
                            method="exact",
                            representative_index=rep_idx,
                            representative_timestamp=rep_ts,
                            member_indices=tuple(m[0] for m in members),
                            member_timestamps=tuple(m[1] for m in members),
                            similarities=tuple(1.0 for _ in members),
                        )
                    )
                    gid += 1
            return groups

        # Sliding temporal window + anchor grouping (O(N * window_size) bounded)
        # Keep active recent anchors within window_size frames
        anchors: list[tuple[int, float, str | int | np.ndarray]] = []
        anchor_groups: dict[int, list[tuple[int, float, float]]] = {}
        bit_len = self.hash_size * self.hash_size

        for seq_idx, frame in enumerate(iterator):
            idx = frame.frame_index if frame.frame_index is not None else seq_idx
            sig = self._signature(frame)

            # Prune expired anchors outside temporal window
            cutoff = seq_idx - self.window_size
            anchors = [a for a in anchors if a[0] >= cutoff]

            matched_anchor_pos: int | None = None
            matched_sim = 0.0
            # Prefer matching most recent anchor first
            for a_seq, _a_ts, a_sig in reversed(anchors):
                sim = self._similarity(a_sig, sig)
                if sim >= self.similarity_threshold:
                    matched_anchor_pos = a_seq
                    matched_sim = sim
                    break

            if matched_anchor_pos is not None:
                anchor_groups[matched_anchor_pos].append((idx, frame.timestamp, round(matched_sim, 6)))
            else:
                anchors.append((seq_idx, frame.timestamp, sig))
                anchor_groups[seq_idx] = [(idx, frame.timestamp, 1.0)]

        _ = bit_len
        groups = []
        gid = 0
        for members in anchor_groups.values():
            if len(members) >= 2:
                rep_idx, rep_ts, _ = members[0]
                groups.append(
                    DuplicateGroup(
                        group_id=gid,
                        method=self.method,
                        representative_index=rep_idx,
                        representative_timestamp=rep_ts,
                        member_indices=tuple(m[0] for m in members),
                        member_timestamps=tuple(m[1] for m in members),
                        similarities=tuple(m[2] for m in members),
                    )
                )
                gid += 1
        return groups
