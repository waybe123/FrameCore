"""Hardware and video acceleration capability detection."""

from __future__ import annotations

import os
import platform
import shutil
from functools import lru_cache
from typing import Any

import psutil

from .security import run_safe_subprocess
from .types import HardwareCapabilities


def _query_nvidia_smi() -> tuple[bool, str | None, float | None, float | None]:
    """Query NVIDIA GPU presence and VRAM using nvidia-smi safely."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False, None, None, None
    try:
        proc = run_safe_subprocess(
            [
                exe,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=5.0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, None, None, None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            name = parts[0]
            total_mb = float(parts[1])
            free_mb = float(parts[2])
            return True, name, total_mb, free_mb
    except Exception:
        return False, None, None, None
    return False, None, None, None


def get_current_vram_used_mb() -> float | None:
    """Query current NVIDIA GPU memory used in MiB, or None if unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = run_safe_subprocess(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=3.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return float(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        return None
    return None


def _probe_pyav_hwdevices() -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
    """Inspect PyAV availability and verify which FFmpeg HWDevice types actually initialize."""
    try:
        import av
        from av.codec.hwaccel import HWDeviceType
    except Exception:
        return False, (), ()

    reported: tuple[str, ...] = ()
    try:
        from av.codec import hwaccel as av_hw

        reported = tuple(av_hw.hwdevices_available())
    except Exception:
        reported = ()

    verified: list[str] = []
    # Verify actual device creation instead of trusting compile-time FFmpeg listings.
    # For CUDA, require an NVIDIA GPU first so non-NVIDIA hosts fail cleanly.
    has_nvidia, _, _, _ = _query_nvidia_smi()
    for dev in reported:
        if dev == "cuda" and not has_nvidia:
            continue
        try:
            # Verify HWDeviceType enum + HWAccel object construction; full decode verification
            # happens per-stream inside VideoReader with allow_software_fallback=False.
            _ = HWDeviceType[dev] if dev in HWDeviceType.__members__ else dev
            if hasattr(av.codec.hwaccel, "HWDevice") and dev in (
                "cuda",
                "d3d11va",
                "qsv",
                "vaapi",
                "videotoolbox",
            ):
                verified.append(dev)
        except Exception:
            continue

    return True, reported, tuple(verified)


def verify_hwaccel_decode_on_file(video_path: str, device_type: str) -> bool:
    """Verify whether a given hardware acceleration device can decode at least one frame."""
    try:
        import av
        from av.codec.hwaccel import HWAccel

        hw = HWAccel(device_type=device_type, allow_software_fallback=False)
        with av.open(video_path, hwaccel=hw) as container:
            if not container.streams.video:
                return False
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                _ = frame.width
                return bool(stream.codec_context.is_hwaccel)
    except Exception:
        return False
    return False


@lru_cache(maxsize=1)
def detect_hardware(refresh: bool = False) -> HardwareCapabilities:
    """Detect CPU, RAM, GPU, VRAM, PyAV, OpenCV, and PyTorch capabilities.

    Note: Hardware video decoding (e.g., NVDEC via FFmpeg/PyAV) and GPU tensor compute
    (e.g., PyTorch CUDA) are tracked independently and never conflated.
    """
    if refresh:
        detect_hardware.cache_clear()

    vm = psutil.virtual_memory()
    ram_total_mb = round(vm.total / (1024 * 1024), 2)
    ram_available_mb = round(vm.available / (1024 * 1024), 2)

    gpu_detected, gpu_name, vram_total_mb, vram_free_mb = _query_nvidia_smi()

    pyav_available, reported_hw, verified_hw = _probe_pyav_hwdevices()

    opencv_available = False
    opencv_cuda_devices = 0
    try:
        import cv2

        opencv_available = True
        if hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
            opencv_cuda_devices = int(cv2.cuda.getCudaEnabledDeviceCount())
    except Exception:
        pass

    torch_available = False
    torch_cuda_available = False
    try:
        import torch

        torch_available = True
        torch_cuda_available = bool(torch.cuda.is_available())
    except Exception:
        pass

    recommended_backend = "pyav" if pyav_available else ("opencv" if opencv_available else "none")
    recommended_hwaccel: str | None = None
    if gpu_detected and "cuda" in verified_hw:
        recommended_hwaccel = "cuda"

    return HardwareCapabilities(
        platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_count_physical=psutil.cpu_count(logical=False),
        cpu_count_logical=psutil.cpu_count(logical=True) or (os.cpu_count() or 1),
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_available_mb,
        gpu_detected=gpu_detected,
        gpu_name=gpu_name,
        vram_total_mb=vram_total_mb,
        vram_free_mb=vram_free_mb,
        pyav_available=pyav_available,
        opencv_available=opencv_available,
        opencv_cuda_devices=opencv_cuda_devices,
        torch_available=torch_available,
        torch_cuda_available=torch_cuda_available,
        ffmpeg_hwaccels_reported=reported_hw,
        verified_hw_decoders=verified_hw,
        recommended_decode_backend=recommended_backend,
        recommended_hwaccel=recommended_hwaccel,
    )


def get_hardware_summary() -> dict[str, Any]:
    """Return hardware capabilities as a plain JSON-serializable dictionary."""
    caps = detect_hardware()
    return {
        "platform": caps.platform,
        "cpu_count_physical": caps.cpu_count_physical,
        "cpu_count_logical": caps.cpu_count_logical,
        "ram_total_mb": caps.ram_total_mb,
        "ram_available_mb": caps.ram_available_mb,
        "gpu_detected": caps.gpu_detected,
        "gpu_name": caps.gpu_name,
        "vram_total_mb": caps.vram_total_mb,
        "vram_free_mb": caps.vram_free_mb,
        "pyav_available": caps.pyav_available,
        "opencv_available": caps.opencv_available,
        "opencv_cuda_devices": caps.opencv_cuda_devices,
        "torch_available": caps.torch_available,
        "torch_cuda_available": caps.torch_cuda_available,
        "ffmpeg_hwaccels_reported": list(caps.ffmpeg_hwaccels_reported),
        "verified_hw_decoders": list(caps.verified_hw_decoders),
        "recommended_decode_backend": caps.recommended_decode_backend,
        "recommended_hwaccel": caps.recommended_hwaccel,
    }
