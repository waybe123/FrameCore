# Licensing & Third-Party Codec Notes

FrameCore itself is licensed under the **MIT License**.

## Underlying Video Backends

- **PyAV (`av`)**: Licensed under the **BSD 3-Clause License**. Pre-built PyPI wheels bundle FFmpeg shared libraries (`libavcodec`, `libavformat`, `libavutil`, `libswscale`, etc.). Depending on the wheel build or system FFmpeg installation, bundled FFmpeg libraries are typically LGPLv2.1+ (or GPLv3 if built with GPL components such as `libx264`/`libx265`). Verify the license of your target FFmpeg distribution when redistributing proprietary binaries.
- **OpenCV (`opencv-python-headless`)**: Licensed under the **Apache 2.0 License** (binary wheels bundle LGPL FFmpeg videoio plugins on desktop platforms).
- **NumPy / SciPy / scikit-image / Pillow / psutil**: Permissive BSD / MIT-compatible licenses.
- **PyTorch (optional)**: BSD-3-Clause license; installed only when using `framecore[torch]`.

## Hardware Acceleration Support

- When using PyAV binary wheels with FFmpeg CUDA/NVDEC (`h264_cuvid`, `hevc_cuvid`, `vp9_cuvid`, `av1_cuvid`) on NVIDIA GPUs, hardware decoding requires a compatible NVIDIA driver at runtime.
- Unsupported codecs (e.g., VP8 on some NVDEC generations) or missing drivers trigger clean fallback to CPU decoding when `hwaccel="auto"` is selected.
