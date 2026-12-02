"""Fuse current shadow scores with aligned scores from the previous frame."""

import numpy as np


def fuse_scores(current, history, valid, confidence, *, mode, weight=0.5, reset=False):
    """Inputs are floating-point scores in [0, 1] on the current frame grid."""
    if mode not in ("off", "fixed", "adaptive"):
        raise ValueError(f"Unknown fusion mode: {mode}")
    if not 0 <= weight <= 1:
        raise ValueError("Weight must be in [0, 1]")
    if mode == "off" or reset:
        return current.copy()
    alpha = weight * (confidence if mode == "adaptive" else 1.0)
    blended = (1 - alpha) * current + alpha * history
    return np.where(valid, blended, current)
