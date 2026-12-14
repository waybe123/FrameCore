# Security Policy

## Reporting a Vulnerability

If you discover a security issue in FrameCore (such as path traversal, unsafe subprocess execution, resource exhaustion, or malformed container handling), please open a private security advisory or report it via GitHub Issues on `waybe123/FrameCore` without posting exploit payloads against third-party systems.

## Security Design Guarantees

- **Zero Telemetry & Zero Network Calls**: FrameCore never transmits video files, frames, or usage telemetry to external servers.
- **Input & Path Validation**: Remote protocol prefixes (`http://`, `pipe:`, `concat:`, etc.) and null bytes are rejected by `validate_video_path`.
- **Resource Bounds**: `SecurityConfig` enforces configurable maximum file sizes (`max_file_size_bytes`) and maximum decoded frame dimensions (`max_width`, `max_height`).
- **Safe Subprocess Handling**: External inspection commands (such as `nvidia-smi`) are invoked strictly with `shell=False`, explicit argument lists, and hard timeouts.
- **Non-Destructive Processing**: FrameCore never modifies or deletes original input video files.
