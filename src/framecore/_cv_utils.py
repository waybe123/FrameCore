"""Shared internal OpenCV/NumPy image conversion helpers."""

from __future__ import annotations

import cv2
import numpy as np

from .types import Frame


def frame_to_gray(frame: Frame) -> np.ndarray:
    """Convert a Frame's array to 2D uint8 grayscale, respecting its color_space."""
    arr = frame.data
    if arr.ndim == 2:
        return arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
    cs = frame.metadata.color_space
    u8 = arr if arr.dtype == np.uint8 else np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    if cs == "BGR":
        return cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)


def frame_to_hsv(frame: Frame) -> np.ndarray:
    """Convert a Frame's array to 3-channel uint8 HSV, respecting its color_space."""
    arr = frame.data
    u8 = arr if arr.dtype == np.uint8 else np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        bgr = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    cs = frame.metadata.color_space
    if cs == "BGR":
        return cv2.cvtColor(u8, cv2.COLOR_BGR2HSV)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)


def frame_to_rgb(frame: Frame) -> np.ndarray:
    """Convert a Frame's array to 3-channel uint8 RGB."""
    arr = frame.data
    u8 = arr if arr.dtype == np.uint8 else np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if frame.metadata.color_space == "BGR":
        return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)
    return u8
