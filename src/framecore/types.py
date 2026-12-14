"""Core data structures and typed records for FrameCore."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class AudioStreamInfo:
    """Metadata describing an audio stream inside a video container."""

    index: int
    codec: str
    sample_rate: int | None
    channels: int | None
    duration: float | None = None
    bit_rate: int | None = None


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Container and video stream metadata."""

    path: str
    source_video_id: str
    container_format: str
    codec: str
    width: int
    height: int
    fps: float
    duration: float
    frame_count: int | None
    is_vfr: bool
    pixel_format: str | None
    bit_rate: int | None
    backend: str
    hwaccel: str | None
    is_hwaccel_active: bool
    audio_streams: tuple[AudioStreamInfo, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    """Geometric transformation record for letterbox padding and coordinate mapping."""

    scale: float
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    src_width: int
    src_height: int
    dst_width: int
    dst_height: int

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        """Map a point from original image coordinates to letterboxed coordinates."""
        return (x * self.scale + self.pad_left, y * self.scale + self.pad_top)

    def unmap_point(self, x: float, y: float) -> tuple[float, float]:
        """Map a point from letterboxed coordinates back to original image coordinates."""
        if self.scale <= 0:
            raise ValueError("Letterbox scale must be positive.")
        orig_x = max(0.0, min(float(self.src_width), (x - self.pad_left) / self.scale))
        orig_y = max(0.0, min(float(self.src_height), (y - self.pad_top) / self.scale))
        return (orig_x, orig_y)

    def map_box(self, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
        """Map a bounding box (x1, y1, x2, y2) to letterboxed coordinates."""
        nx1, ny1 = self.map_point(x1, y1)
        nx2, ny2 = self.map_point(x2, y2)
        return (nx1, ny1, nx2, ny2)

    def unmap_box(self, x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
        """Map a bounding box (x1, y1, x2, y2) back to original coordinates."""
        ox1, oy1 = self.unmap_point(x1, y1)
        ox2, oy2 = self.unmap_point(x2, y2)
        return (ox1, oy1, ox2, oy2)


@dataclass(frozen=True, slots=True)
class FrameMetadata:
    """Provenance and geometry metadata attached to a decoded or processed frame."""

    source_video_id: str
    frame_index: int | None
    timestamp: float
    sampling_method: str
    original_resolution: tuple[int, int]
    current_resolution: tuple[int, int]
    color_space: str = "RGB"
    is_keyframe: bool | None = None
    letterbox: LetterboxInfo | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Frame:
    """In-memory video frame carrying pixel data and provenance metadata."""

    data: NDArray[Any]
    metadata: FrameMetadata

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def timestamp(self) -> float:
        return self.metadata.timestamp

    @property
    def frame_index(self) -> int | None:
        return self.metadata.frame_index

    def copy(self, data: NDArray[Any] | None = None, **meta_updates: Any) -> Frame:
        """Create a shallow copy of the frame with updated array or metadata fields."""
        new_data = self.data if data is None else data
        m = self.metadata
        new_meta = FrameMetadata(
            source_video_id=meta_updates.get("source_video_id", m.source_video_id),
            frame_index=meta_updates.get("frame_index", m.frame_index),
            timestamp=meta_updates.get("timestamp", m.timestamp),
            sampling_method=meta_updates.get("sampling_method", m.sampling_method),
            original_resolution=meta_updates.get("original_resolution", m.original_resolution),
            current_resolution=meta_updates.get(
                "current_resolution",
                (int(new_data.shape[1]), int(new_data.shape[0])) if new_data.ndim >= 2 else m.current_resolution,
            ),
            color_space=meta_updates.get("color_space", m.color_space),
            is_keyframe=meta_updates.get("is_keyframe", m.is_keyframe),
            letterbox=meta_updates.get("letterbox", m.letterbox),
            extra=meta_updates.get("extra", dict(m.extra)),
        )
        return Frame(data=new_data, metadata=new_meta)


@dataclass(frozen=True, slots=True)
class SceneBoundary:
    """Detected shot boundary interval."""

    scene_index: int
    start_frame: int
    end_frame: int
    start_timestamp: float
    end_timestamp: float
    duration: float
    representative_frame_index: int
    representative_timestamp: float
    score: float
    method: str
    representative_frame: Frame | None = None


@dataclass(frozen=True, slots=True)
class MotionInterval:
    """Time interval classified as low or high motion."""

    kind: str  # "low" or "high"
    start_timestamp: float
    end_timestamp: float
    duration: float
    start_frame: int
    end_frame: int
    mean_magnitude: float


@dataclass(frozen=True, slots=True)
class FrameMotion:
    """Per-frame-pair motion measurement in pixel displacement / intensity units."""

    frame_index: int | None
    timestamp: float
    mean_magnitude: float
    median_magnitude: float
    max_magnitude: float
    p95_magnitude: float
    active_ratio: float


@dataclass(frozen=True, slots=True)
class MotionStats:
    """Summary motion analysis across a video or sampled frame sequence."""

    method: str
    sample_count: int
    mean_magnitude: float
    median_magnitude: float
    p95_magnitude: float
    max_magnitude: float
    histogram_bins: tuple[float, ...]
    histogram_counts: tuple[int, ...]
    low_motion_intervals: tuple[MotionInterval, ...]
    high_motion_intervals: tuple[MotionInterval, ...]
    per_frame: tuple[FrameMotion, ...] = ()
    units_note: str = "Pixel displacement / normalized pixel intensity difference; not physical velocity."


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    """Heuristic image quality metrics for a single frame."""

    frame_index: int | None
    timestamp: float
    brightness: float
    contrast: float
    sharpness: float
    gradient_magnitude: float
    entropy: float
    dark_pixel_ratio: float
    bright_pixel_ratio: float
    saturation: float
    noise_estimate: float
    is_blurry: bool
    exposure_status: str  # "normal", "underexposed", "overexposed"
    quality_score: float  # Heuristic 0-100 score, not human-validated MOS


@dataclass(frozen=True, slots=True)
class DuplicateGroup:
    """Group of exact or near-duplicate frames."""

    group_id: int
    method: str
    representative_index: int
    representative_timestamp: float
    member_indices: tuple[int, ...]
    member_timestamps: tuple[float, ...]
    similarities: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class FreezeInterval:
    """Detected black, near-black, frozen, or long static interval."""

    kind: str  # "black", "near_black", "frozen", "static"
    start_frame: int
    end_frame: int
    start_timestamp: float
    end_timestamp: float
    duration: float
    frame_count: int
    mean_score: float


@dataclass(frozen=True, slots=True)
class HardwareCapabilities:
    """Detected hardware and decoding/compute backend capabilities."""

    platform: str
    cpu_count_physical: int | None
    cpu_count_logical: int
    ram_total_mb: float
    ram_available_mb: float
    gpu_detected: bool
    gpu_name: str | None
    vram_total_mb: float | None
    vram_free_mb: float | None
    pyav_available: bool
    opencv_available: bool
    opencv_cuda_devices: int
    torch_available: bool
    torch_cuda_available: bool
    ffmpeg_hwaccels_reported: tuple[str, ...]
    verified_hw_decoders: tuple[str, ...]
    recommended_decode_backend: str
    recommended_hwaccel: str | None


@dataclass(frozen=True, slots=True)
class BatchItemResult:
    """Result for a single video processed inside a batch job."""

    path: str
    source_video_id: str
    status: str  # "success", "failed", "timeout", "cancelled"
    frames_processed: int
    duration_seconds: float
    output_dir: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Aggregated summary of a batch processing run."""

    total_videos: int
    succeeded: int
    failed: int
    timed_out: int
    cancelled: int
    total_frames_processed: int
    elapsed_seconds: float
    items: tuple[BatchItemResult, ...]
