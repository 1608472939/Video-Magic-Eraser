"""Frame-level OpenCV inpainting for paired BGR frames and binary masks."""

import cv2
import numpy as np


def repair_frame(frame, mask, *, frame_id, radius=3):
    if frame is None or mask is None:
        raise ValueError(f"Frame {frame_id}: missing frame or mask")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"Frame {frame_id}: expected a uint8 BGR frame")
    if mask.shape != frame.shape[:2] or mask.dtype != np.uint8:
        raise ValueError(f"Frame {frame_id}: expected a matching uint8 grayscale mask")
    if np.any((mask != 0) & (mask != 255)):
        raise ValueError(f"Frame {frame_id}: mask values must be 0 or 255")
    if not np.any(mask):
        return frame.copy()
    return cv2.inpaint(frame, mask, radius, cv2.INPAINT_TELEA)
