"""Input validation, safety limits, and safe subprocess execution helpers."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .exceptions import ProcessingTimeoutError, SecurityValidationError, UnsupportedFormatError

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
DEFAULT_MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024 * 1024  # 10 GiB
DEFAULT_MAX_FRAME_WIDTH: int = 8192
DEFAULT_MAX_FRAME_HEIGHT: int = 8192


@dataclass(frozen=True, slots=True)
class SecurityConfig:
    """Configurable security and resource bounds for untrusted video inputs."""

    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES
    max_width: int = DEFAULT_MAX_FRAME_WIDTH
    max_height: int = DEFAULT_MAX_FRAME_HEIGHT
    allowed_extensions: frozenset[str] = SUPPORTED_VIDEO_EXTENSIONS
    enforce_extension: bool = True
    subprocess_timeout: float = 30.0


def validate_video_path(
    path: str | os.PathLike[str],
    config: SecurityConfig | None = None,
) -> Path:
    """Validate that a video path exists, is a regular file, and respects limits."""
    cfg = config or SecurityConfig()
    raw = str(path)
    if not raw or "\x00" in raw:
        raise SecurityValidationError("Invalid empty or null-byte file path.")

    # Reject URL/protocol prefixes to avoid unintended network or pipe execution.
    lowered = raw.lower()
    if "://" in lowered or lowered.startswith(("pipe:", "concat:", "http:", "https:", "rtsp:", "rtmp:")):
        raise SecurityValidationError(f"Remote or protocol paths are not permitted: {raw}")

    resolved = Path(raw).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Video file does not exist: {resolved}")
    if not resolved.is_file():
        raise SecurityValidationError(f"Path is not a regular file: {resolved}")

    ext = resolved.suffix.lower()
    if cfg.enforce_extension and ext not in cfg.allowed_extensions:
        raise UnsupportedFormatError(
            f"Unsupported video extension '{ext}'. Supported: {sorted(cfg.allowed_extensions)}"
        )

    size = resolved.stat().st_size
    if size <= 0:
        raise SecurityValidationError(f"Video file is empty (0 bytes): {resolved}")
    if size > cfg.max_file_size_bytes:
        raise SecurityValidationError(
            f"Video file size ({size} bytes) exceeds limit ({cfg.max_file_size_bytes} bytes)."
        )
    return resolved


def validate_frame_dimensions(
    width: int,
    height: int,
    config: SecurityConfig | None = None,
) -> None:
    """Validate decoded video dimensions against configured bounds."""
    cfg = config or SecurityConfig()
    if width <= 0 or height <= 0:
        raise SecurityValidationError(f"Invalid frame dimensions: {width}x{height}")
    if width > cfg.max_width or height > cfg.max_height:
        raise SecurityValidationError(
            f"Frame dimensions {width}x{height} exceed safety limit {cfg.max_width}x{cfg.max_height}."
        )


def validate_output_directory(path: str | os.PathLike[str]) -> Path:
    """Resolve and ensure an output directory exists safely."""
    raw = str(path)
    if not raw or "\x00" in raw:
        raise SecurityValidationError("Invalid output directory path.")
    resolved = Path(raw).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def compute_source_video_id(path: Path) -> str:
    """Generate a deterministic, non-reversible identifier for a video file."""
    stat = path.stat()
    payload = f"{path.name}:{stat.st_size}:{int(stat.st_mtime_ns)}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def run_safe_subprocess(
    args: Sequence[str],
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess safely without a shell and with strict timeout handling."""
    if not args:
        raise SecurityValidationError("Subprocess argument list cannot be empty.")
    clean_args = [str(a) for a in args]
    for arg in clean_args:
        if "\x00" in arg:
            raise SecurityValidationError("Subprocess arguments must not contain null bytes.")
    try:
        return subprocess.run(
            clean_args,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProcessingTimeoutError(f"Subprocess timed out after {timeout}s: {clean_args[0]}") from exc
