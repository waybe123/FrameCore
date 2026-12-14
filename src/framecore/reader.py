"""Unified streaming video reader engine supporting PyAV and OpenCV backends."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .exceptions import (
    BackendUnavailableError,
    SeekError,
    VideoCorruptError,
    VideoOpenError,
)
from .hardware import detect_hardware
from .security import (
    SecurityConfig,
    compute_source_video_id,
    validate_frame_dimensions,
    validate_video_path,
)
from .types import AudioStreamInfo, Frame, FrameMetadata, VideoMetadata

BackendName = Literal["auto", "pyav", "opencv"]
HWAccelName = Literal["none", "auto", "cuda", "d3d11va", "qsv", "vaapi", "videotoolbox"]
ColorSpace = Literal["RGB", "BGR", "GRAY"]


def _convert_rgb_frame(rgb: np.ndarray, color_space: ColorSpace) -> np.ndarray:
    """Convert an RGB uint8 HxWx3 array into the requested color space."""
    if color_space == "RGB":
        return rgb
    import cv2

    if color_space == "BGR":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if color_space == "GRAY":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Unsupported color_space: {color_space}")


class VideoReader:
    """Memory-efficient streaming video reader with PyAV and OpenCV backends.

    Frames are decoded lazily on demand and never buffered all at once in RAM.
    Supports sequential iteration, timestamp-based seeking, VFR timestamp handling,
    audio/codec metadata inspection, and optional FFmpeg/PyAV hardware decoding.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        backend: BackendName = "auto",
        hwaccel: HWAccelName = "none",
        color_space: ColorSpace = "RGB",
        security: SecurityConfig | None = None,
    ) -> None:
        self._security = security or SecurityConfig()
        self._path: Path = validate_video_path(path, self._security)
        self._source_video_id: str = compute_source_video_id(self._path)
        self._color_space: ColorSpace = color_space
        self._requested_backend: BackendName = backend
        self._requested_hwaccel: HWAccelName = hwaccel

        self._backend: str = self._resolve_backend(backend)
        self._hwaccel_used: str | None = None
        self._is_hwaccel_active: bool = False
        self._closed: bool = False

        # Backend handles
        self._av_container: Any = None
        self._av_stream: Any = None
        self._cv_cap: Any = None

        self._seq_index: int = 0
        self._last_timestamp: float = 0.0
        self._eof: bool = False

        self._metadata: VideoMetadata = self._open_and_inspect()

    @staticmethod
    def _resolve_backend(requested: BackendName) -> str:
        caps = detect_hardware()
        if requested == "auto":
            if caps.pyav_available:
                return "pyav"
            if caps.opencv_available:
                return "opencv"
            raise BackendUnavailableError("Neither PyAV nor OpenCV is available.")
        if requested == "pyav":
            if not caps.pyav_available:
                raise BackendUnavailableError("PyAV backend requested but 'av' is not installed.")
            return "pyav"
        if requested == "opencv":
            if not caps.opencv_available:
                raise BackendUnavailableError("OpenCV backend requested but 'cv2' is not installed.")
            return "opencv"
        raise ValueError(f"Unknown backend: {requested}")

    def _open_pyav_container(self, hwaccel_dev: str | None) -> tuple[Any, Any, bool]:
        import av
        from av.codec.hwaccel import HWAccel

        kwargs: dict[str, Any] = {}
        if hwaccel_dev is not None:
            kwargs["hwaccel"] = HWAccel(device_type=hwaccel_dev, allow_software_fallback=False)

        container = av.open(str(self._path), **kwargs)
        if not container.streams.video:
            container.close()
            raise VideoOpenError(f"No video stream found in file: {self._path}")
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        is_hw = bool(getattr(stream.codec_context, "is_hwaccel", False))
        return container, stream, is_hw

    def _open_and_inspect(self) -> VideoMetadata:
        if self._backend == "pyav":
            return self._init_pyav()
        return self._init_opencv()

    def _init_pyav(self) -> VideoMetadata:
        import av

        hw_candidates: list[str | None]
        if self._requested_hwaccel == "none":
            hw_candidates = [None]
        elif self._requested_hwaccel == "auto":
            caps = detect_hardware()
            hw_candidates = [caps.recommended_hwaccel, None] if caps.recommended_hwaccel else [None]
        else:
            hw_candidates = [self._requested_hwaccel]

        last_err: Exception | None = None
        container = None
        stream = None
        hw_used: str | None = None
        hw_active = False

        for candidate in hw_candidates:
            try:
                container, stream, hw_active = self._open_pyav_container(candidate)
                # Probe one packet/frame decode when hardware accel is requested so we do not
                # falsely claim hwaccel on unsupported codecs (e.g., VP8 on NVDEC).
                if candidate is not None:
                    probed_ok = False
                    for _frame in container.decode(stream):
                        hw_active = bool(getattr(stream.codec_context, "is_hwaccel", False))
                        probed_ok = hw_active
                        break
                    if not probed_ok:
                        container.close()
                        raise BackendUnavailableError(
                            f"Hardware decoder '{candidate}' could not hardware-decode stream."
                        )
                    # Seek back to start after probe
                    container.seek(0)
                hw_used = candidate if hw_active else None
                break
            except Exception as exc:
                last_err = exc
                if container is not None:
                    with contextlib.suppress(Exception):
                        container.close()
                    container = None
                if candidate is None:
                    break

        if container is None or stream is None:
            if self._requested_hwaccel not in ("none", "auto"):
                raise BackendUnavailableError(
                    f"Requested hardware acceleration '{self._requested_hwaccel}' failed: {last_err}"
                ) from last_err
            raise VideoOpenError(f"Failed to open video with PyAV: {self._path} ({last_err})") from last_err

        self._av_container = container
        self._av_stream = stream
        self._hwaccel_used = hw_used
        self._is_hwaccel_active = hw_active
        self._av_decoder_iter = None

        cctx = stream.codec_context
        width = int(cctx.width or 0)
        height = int(cctx.height or 0)
        validate_frame_dimensions(width, height, self._security)

        avg_rate = float(stream.average_rate) if stream.average_rate else 0.0
        base_rate = float(stream.base_rate) if stream.base_rate else avg_rate
        fps = avg_rate if avg_rate > 0 else (base_rate if base_rate > 0 else 0.0)
        is_vfr = False
        if avg_rate > 0 and base_rate > 0:
            rel_diff = abs(avg_rate - base_rate) / max(avg_rate, base_rate)
            if rel_diff > 0.015:
                is_vfr = True

        duration = 0.0
        if stream.duration is not None and stream.time_base is not None:
            duration = max(0.0, float(stream.duration * stream.time_base))
        elif container.duration is not None:
            duration = max(0.0, float(container.duration / av.time_base))

        frame_count: int | None = int(stream.frames) if stream.frames and stream.frames > 0 else None

        audio_infos: list[AudioStreamInfo] = []
        for idx, astream in enumerate(container.streams.audio):
            acctx = astream.codec_context
            adur = (
                float(astream.duration * astream.time_base)
                if astream.duration is not None and astream.time_base is not None
                else None
            )
            audio_infos.append(
                AudioStreamInfo(
                    index=idx,
                    codec=str(acctx.name or "unknown"),
                    sample_rate=int(acctx.sample_rate) if getattr(acctx, "sample_rate", None) else None,
                    channels=int(acctx.channels) if getattr(acctx, "channels", None) else None,
                    duration=adur,
                    bit_rate=int(acctx.bit_rate) if getattr(acctx, "bit_rate", None) else None,
                )
            )

        return VideoMetadata(
            path=str(self._path),
            source_video_id=self._source_video_id,
            container_format=str(container.format.name),
            codec=str(cctx.name or "unknown"),
            width=width,
            height=height,
            fps=round(fps, 6),
            duration=round(duration, 6),
            frame_count=frame_count,
            is_vfr=is_vfr,
            pixel_format=str(cctx.pix_fmt) if getattr(cctx, "pix_fmt", None) else None,
            bit_rate=int(container.bit_rate) if getattr(container, "bit_rate", None) else None,
            backend="pyav",
            hwaccel=self._hwaccel_used,
            is_hwaccel_active=self._is_hwaccel_active,
            audio_streams=tuple(audio_infos),
            extra={
                "avg_rate": avg_rate,
                "base_rate": base_rate,
                "time_base": str(stream.time_base) if stream.time_base else None,
            },
        )

    def _init_opencv(self) -> VideoMetadata:
        import cv2

        if self._requested_hwaccel not in ("none", "auto"):
            raise BackendUnavailableError(
                f"OpenCV backend does not support explicit hwaccel='{self._requested_hwaccel}'."
            )
        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise VideoOpenError(f"Failed to open video with OpenCV: {self._path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            cap.release()
            raise VideoOpenError(f"Invalid stream dimensions in OpenCV: {self._path}")
        validate_frame_dimensions(width, height, self._security)

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_count = raw_frames if raw_frames > 0 else None
        duration = (frame_count / fps) if (frame_count and fps > 0) else 0.0

        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
        self._cv_cap = cap

        return VideoMetadata(
            path=str(self._path),
            source_video_id=self._source_video_id,
            container_format=self._path.suffix.lstrip(".").lower(),
            codec=fourcc or "unknown",
            width=width,
            height=height,
            fps=round(fps, 6),
            duration=round(duration, 6),
            frame_count=frame_count,
            is_vfr=False,
            pixel_format=None,
            bit_rate=None,
            backend="opencv",
            hwaccel=None,
            is_hwaccel_active=False,
            audio_streams=(),
            extra={"opencv_backend": cap.getBackendName() if hasattr(cap, "getBackendName") else "unknown"},
        )

    @property
    def metadata(self) -> VideoMetadata:
        return self._metadata

    @property
    def path(self) -> Path:
        return self._path

    @property
    def source_video_id(self) -> str:
        return self._source_video_id

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise VideoOpenError("VideoReader is closed.")

    def _pts_to_seconds(self, av_frame: Any) -> tuple[float, bool]:
        """Compute presentation timestamp in seconds from PyAV frame PTS."""
        stream = self._av_stream
        tb = stream.time_base
        start_pts = stream.start_time or 0
        if av_frame.pts is not None and tb is not None:
            ts = float((av_frame.pts - start_pts) * tb)
            return max(0.0, ts), False
        if av_frame.dts is not None and tb is not None:
            ts = float((av_frame.dts - start_pts) * tb)
            return max(0.0, ts), True
        # Fallback estimate only if container provides neither PTS nor DTS
        fps = self._metadata.fps if self._metadata.fps > 0 else 30.0
        return self._seq_index / fps, True

    def _make_frame(
        self,
        data: np.ndarray,
        frame_index: int | None,
        timestamp: float,
        sampling_method: str = "sequential",
        is_keyframe: bool | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Frame:
        h, w = data.shape[:2]
        meta = FrameMetadata(
            source_video_id=self._source_video_id,
            frame_index=frame_index,
            timestamp=round(float(timestamp), 6),
            sampling_method=sampling_method,
            original_resolution=(self._metadata.width, self._metadata.height),
            current_resolution=(int(w), int(h)),
            color_space=self._color_space,
            is_keyframe=is_keyframe,
            extra=extra or {},
        )
        return Frame(data=data, metadata=meta)

    def _iter_pyav_decoded(self) -> Iterator[Any]:
        """Yield PyAV frames from current position (container.demux flushes at EOF)."""
        try:
            for packet in self._av_container.demux(self._av_stream):
                yield from packet.decode()
        except Exception as exc:
            raise VideoCorruptError(f"Error decoding video '{self._path}': {exc}") from exc

    def reset(self) -> None:
        """Reset reader position back to the start of the video."""
        self._ensure_open()
        self._seq_index = 0
        self._last_timestamp = 0.0
        self._eof = False
        if self._backend == "pyav":
            try:
                self._av_container.seek(0)
                self._av_stream.codec_context.flush_buffers()
                self._av_decoder_iter = None
            except Exception as exc:
                raise SeekError(f"Failed to reset PyAV stream to start: {exc}") from exc
        else:
            import cv2

            self._cv_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def read_frame(self) -> Frame | None:
        """Read the next sequential frame, or return None at EOF."""
        self._ensure_open()
        if self._eof:
            return None

        if self._backend == "pyav":
            if self._av_decoder_iter is None:
                self._av_decoder_iter = self._iter_pyav_decoded()
            try:
                av_frame = next(self._av_decoder_iter)
            except StopIteration:
                self._eof = True
                return None

            ts, estimated = self._pts_to_seconds(av_frame)
            rgb = av_frame.to_ndarray(format="rgb24")
            data = _convert_rgb_frame(rgb, self._color_space)
            is_kf = bool(getattr(av_frame, "key_frame", False))
            idx = self._seq_index if self._seq_index is not None else None
            if idx is not None:
                self._seq_index += 1
            self._last_timestamp = ts
            return self._make_frame(
                data=data,
                frame_index=idx,
                timestamp=ts,
                sampling_method="sequential",
                is_keyframe=is_kf,
                extra={"timestamp_estimated": estimated} if estimated else {},
            )

        import cv2

        ok, bgr = self._cv_cap.read()
        if not ok or bgr is None:
            self._eof = True
            return None
        pos_msec = float(self._cv_cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        ts = pos_msec / 1000.0 if pos_msec > 0 else (
            self._seq_index / self._metadata.fps if self._metadata.fps > 0 else 0.0
        )
        if self._color_space == "BGR":
            data = bgr
        elif self._color_space == "RGB":
            data = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            data = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        idx = self._seq_index
        self._seq_index += 1
        self._last_timestamp = ts
        return self._make_frame(
            data=data,
            frame_index=idx,
            timestamp=ts,
            sampling_method="sequential",
            is_keyframe=None,
        )

    def seek(self, timestamp: float) -> Frame | None:
        """Seek accurately to the first frame at or after ``timestamp`` seconds."""
        self._ensure_open()
        if timestamp < 0:
            raise SeekError(f"Seek timestamp must be non-negative, got {timestamp}")

        self._eof = False
        if self._backend == "pyav":
            stream = self._av_stream
            tb = stream.time_base
            start_pts = stream.start_time or 0
            if tb is None:
                raise SeekError("Stream has no time_base for seeking.")

            target_pts = start_pts + int(round(timestamp / float(tb)))
            try:
                self._av_container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                stream.codec_context.flush_buffers()
            except Exception as exc:
                raise SeekError(f"PyAV seek failed at {timestamp}s: {exc}") from exc

            # After seeking to keyframe, frame_index is no longer sequentially known
            # unless seeking to t=0.
            known_idx: int | None = 0 if timestamp == 0.0 else None
            self._seq_index = 0 if timestamp == 0.0 else -1
            self._av_decoder_iter = self._iter_pyav_decoded()

            epsilon = 1e-4
            last_frame: Frame | None = None
            for av_frame in self._av_decoder_iter:
                ts, estimated = self._pts_to_seconds(av_frame)
                rgb = av_frame.to_ndarray(format="rgb24")
                data = _convert_rgb_frame(rgb, self._color_space)
                is_kf = bool(getattr(av_frame, "key_frame", False))
                frame = self._make_frame(
                    data=data,
                    frame_index=known_idx,
                    timestamp=ts,
                    sampling_method="seek",
                    is_keyframe=is_kf,
                    extra={"timestamp_estimated": estimated} if estimated else {},
                )
                last_frame = frame
                if known_idx is not None:
                    known_idx += 1
                    self._seq_index = known_idx
                if ts + epsilon >= timestamp:
                    self._last_timestamp = ts
                    return frame
            return last_frame

        import cv2

        self._cv_cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ok, bgr = self._cv_cap.read()
        if not ok or bgr is None:
            return None
        pos_msec = float(self._cv_cap.get(cv2.CAP_PROP_POS_MSEC) or (timestamp * 1000.0))
        ts = pos_msec / 1000.0
        if self._color_space == "BGR":
            data = bgr
        elif self._color_space == "RGB":
            data = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            data = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self._seq_index = -1
        return self._make_frame(
            data=data,
            frame_index=None,
            timestamp=ts,
            sampling_method="seek",
            is_keyframe=None,
        )

    def iter_frames(
        self,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
        max_frames: int | None = None,
    ) -> Iterator[Frame]:
        """Iterate lazily over frames in the stream without loading the video into RAM."""
        self._ensure_open()
        if start_time is not None and start_time > 0:
            first = self.seek(start_time)
            if first is None:
                return
            if end_time is not None and first.timestamp > end_time:
                return
            yielded = 0
            if max_frames is None or yielded < max_frames:
                yield first
                yielded += 1
            while max_frames is None or yielded < max_frames:
                frame = self.read_frame()
                if frame is None:
                    break
                if end_time is not None and frame.timestamp > end_time:
                    break
                yield frame
                yielded += 1
            return

        self.reset()
        yielded = 0
        while max_frames is None or yielded < max_frames:
            frame = self.read_frame()
            if frame is None:
                break
            if end_time is not None and frame.timestamp > end_time:
                break
            yield frame
            yielded += 1

    def __iter__(self) -> Iterator[Frame]:
        return self.iter_frames()

    def close(self) -> None:
        """Release underlying decoder handles."""
        if self._closed:
            return
        self._closed = True
        if self._av_container is not None:
            with contextlib.suppress(Exception):
                self._av_container.close()
            self._av_container = None
            self._av_stream = None
        if self._cv_cap is not None:
            with contextlib.suppress(Exception):
                self._cv_cap.release()
            self._cv_cap = None

    def __enter__(self) -> VideoReader:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
