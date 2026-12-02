"""Create paired PNG fixtures and export a verified 24-frame MP4."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.inpainting.opencv_adapter import repair_frame


def main():
    output = Path("artifacts/opencv-smoke")
    for directory in ("frames", "masks", "repaired"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    video = output / "repaired.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12, (96, 64))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open {video} for writing")
    elapsed = 0.0
    try:
        for index in range(24):
            clean = np.full((64, 96, 3), (55, 110, 165), dtype=np.uint8)
            frame = clean.copy()
            mask = np.zeros(clean.shape[:2], dtype=np.uint8)
            if index:
                mask[24:34, index + 10:index + 20] = 255
                frame[mask == 255] = 0
            started = perf_counter()
            repaired = repair_frame(frame, mask, frame_id=index)
            elapsed += perf_counter() - started
            assert repaired.shape == frame.shape
            assert np.array_equal(repaired[mask == 0], frame[mask == 0])
            assert np.abs(repaired.astype(int) - clean).max() <= 10
            for directory, pixels in (("frames", frame), ("masks", mask), ("repaired", repaired)):
                path = output / directory / f"{index:06d}.png"
                if not cv2.imwrite(str(path), pixels):
                    raise RuntimeError(f"Cannot write {path}")
            writer.write(repaired)
    finally:
        writer.release()
    print(f"24 frames, adapter time {elapsed * 1000:.2f} ms, output {video}")


if __name__ == "__main__":
    main()
