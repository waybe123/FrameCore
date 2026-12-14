"""FrameCore: lightweight, hardware-aware video processing SDK for computer vision pipelines."""

from ._version import __version__
from .batch import BatchProcessor, CancellationToken, scan_video_directory
from .duplicates import DuplicateDetector, compute_dhash, compute_exact_hash, compute_phash
from .exceptions import (
    BackendUnavailableError,
    FrameCoreError,
    ProcessingTimeoutError,
    SecurityValidationError,
    SeekError,
    UnsupportedFormatError,
    VideoCorruptError,
    VideoOpenError,
)
from .export import DatasetExporter, source_group_split
from .freeze import FreezeDetector
from .hardware import detect_hardware, get_hardware_summary
from .motion import MotionAnalyzer
from .pipeline import FramePipeline
from .quality import QualityAnalyzer, QualityThresholds
from .reader import VideoReader
from .sampler import TemporalSampler
from .scenes import SceneDetector
from .security import SecurityConfig
from .types import (
    AudioStreamInfo,
    BatchItemResult,
    BatchResult,
    DuplicateGroup,
    Frame,
    FrameMetadata,
    FrameMotion,
    FreezeInterval,
    HardwareCapabilities,
    LetterboxInfo,
    MotionInterval,
    MotionStats,
    QualityMetrics,
    SceneBoundary,
    VideoMetadata,
)

__all__ = [
    "__version__",
    "AudioStreamInfo",
    "BackendUnavailableError",
    "BatchItemResult",
    "BatchProcessor",
    "BatchResult",
    "CancellationToken",
    "DatasetExporter",
    "DuplicateDetector",
    "DuplicateGroup",
    "Frame",
    "FrameCoreError",
    "FrameMetadata",
    "FrameMotion",
    "FramePipeline",
    "FreezeDetector",
    "FreezeInterval",
    "HardwareCapabilities",
    "LetterboxInfo",
    "MotionAnalyzer",
    "MotionInterval",
    "MotionStats",
    "ProcessingTimeoutError",
    "QualityAnalyzer",
    "QualityMetrics",
    "QualityThresholds",
    "SceneBoundary",
    "SceneDetector",
    "SecurityConfig",
    "SecurityValidationError",
    "SeekError",
    "TemporalSampler",
    "UnsupportedFormatError",
    "VideoCorruptError",
    "VideoMetadata",
    "VideoOpenError",
    "VideoReader",
    "compute_dhash",
    "compute_exact_hash",
    "compute_phash",
    "detect_hardware",
    "get_hardware_summary",
    "scan_video_directory",
    "source_group_split",
]
