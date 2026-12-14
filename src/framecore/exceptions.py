"""Custom exceptions for FrameCore."""

from __future__ import annotations


class FrameCoreError(Exception):
    """Base exception for all FrameCore errors."""


class VideoOpenError(FrameCoreError):
    """Raised when a video file cannot be opened or has no valid video stream."""


class VideoCorruptError(FrameCoreError):
    """Raised when a video stream is corrupted or fails decoding."""


class UnsupportedFormatError(FrameCoreError):
    """Raised when a file format or codec is not supported."""


class SecurityValidationError(FrameCoreError):
    """Raised when input validation or security limits are violated."""


class SeekError(FrameCoreError):
    """Raised when seeking to a timestamp or frame index fails."""


class ProcessingTimeoutError(FrameCoreError):
    """Raised when video processing exceeds the configured timeout."""


class BackendUnavailableError(FrameCoreError):
    """Raised when a requested decoding or compute backend is unavailable."""
