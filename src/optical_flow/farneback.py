"""Align previous-frame data to the current frame."""

import cv2
import numpy as np


def bidirectional_flow(previous_gray, current_gray):
    parameters = (0.5, 3, 15, 3, 5, 1.2, 0)
    forward = cv2.calcOpticalFlowFarneback(previous_gray, current_gray, None, *parameters)
    backward = cv2.calcOpticalFlowFarneback(current_gray, previous_gray, None, *parameters)
    return forward, backward


def align_history(history, previous_gray, current_gray, forward, backward):
    """Return aligned scores, valid samples and per-pixel confidence."""
    height, width = current_gray.shape
    y, x = np.indices((height, width), dtype=np.float32)
    x += backward[..., 0]
    y += backward[..., 1]
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    aligned = cv2.remap(history, x, y, cv2.INTER_LINEAR)
    reverse = cv2.remap(forward, x, y, cv2.INTER_LINEAR)
    previous = cv2.remap(previous_gray.astype(np.float32), x, y, cv2.INTER_LINEAR)
    cycle_error = np.linalg.norm(backward + reverse, axis=2)
    brightness_error = np.abs(previous - current_gray)
    valid = inside & (cycle_error <= 1.5) & (brightness_error <= 35)
    confidence = np.where(valid, np.exp(-cycle_error / 1.5 - brightness_error / 35), 0)
    return aligned, valid, confidence
