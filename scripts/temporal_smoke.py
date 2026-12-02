"""Verify flow direction, invalid regions, and temporal fusion on a known translation."""

import cv2
import numpy as np

from src.optical_flow.farneback import align_history, bidirectional_flow
from src.temporal_consistency.fusion import fuse_scores
from scripts.temporal_fixture import reset_reason


def main():
    rng = np.random.default_rng(42)
    previous = cv2.GaussianBlur(rng.integers(0, 256, (96, 128), dtype=np.uint8), (5, 5), 0)
    transform = np.float32([[1, 0, 5], [0, 1, 0]])
    current = cv2.warpAffine(previous, transform, (128, 96))
    forward, backward = bidirectional_flow(previous, current)
    interior = np.s_[20:-20, 20:-20, 0]
    assert abs(np.median(forward[interior]) - 5) < 0.3
    assert abs(np.median(backward[interior]) + 5) < 0.3

    history = np.zeros(previous.shape, np.float32)
    history[35:60, 35:65] = 1
    expected = cv2.warpAffine(history, transform, (128, 96))
    current[40:55, 85:105] = 255
    aligned, valid, confidence = align_history(history, previous, current, forward, backward)
    assert np.abs(aligned - expected).mean() < 0.01
    assert not valid[20:-20, :4].any()
    assert not valid[40:55, 85:105].any()
    cut = np.full_like(current, 255)
    cut_forward, cut_backward = bidirectional_flow(previous, cut)
    _, cut_valid, _ = align_history(history, previous, cut, cut_forward, cut_backward)
    assert reset_reason(cut_valid, expected) == "low_overlap"
    assert reset_reason(valid, np.zeros_like(expected)) == "shadow_absent"
    fast_backward = np.zeros_like(backward)
    fast_backward[..., 0] = -96
    fast_forward = -fast_backward
    fast_frame = cv2.warpAffine(previous, np.float32([[1, 0, 96], [0, 1, 0]]), (128, 96))
    _, fast_valid, _ = align_history(history, previous, fast_frame, fast_forward, fast_backward)
    assert reset_reason(fast_valid, expected) == "low_overlap"

    noisy = np.clip(expected + rng.normal(0, 0.25, expected.shape), 0, 1).astype(np.float32)
    print(f"Valid coverage: {valid.mean():.2%}")
    for mode in ("off", "fixed", "adaptive"):
        result = fuse_scores(noisy, aligned, valid, confidence, mode=mode)
        assert np.array_equal(result[~valid], noisy[~valid])
        reset = fuse_scores(noisy, aligned, valid, confidence, mode=mode, reset=True)
        assert np.array_equal(reset, noisy)
        error = np.abs(result - expected)[valid].mean()
        print(f"{mode}: valid-region MAE vs synthetic ground truth {error:.4f}")


if __name__ == "__main__":
    main()
