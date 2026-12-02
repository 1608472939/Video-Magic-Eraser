"""Run the OpenCV baseline on the project's left-shadow fixture."""

import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from src.inpainting.opencv_adapter import repair_frame


def read_image(archive, name, mode):
    return cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), mode)


def main():
    output = Path("artifacts/left-shadow")
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile("tests/fixtures/left-shadow-integration.zip") as archive:
        manifest = json.loads(archive.read("manifest.json"))
        width, height = manifest["width"], manifest["height"]
        indices = range(manifest["first_index"], manifest["last_index"] + 1)
        if len(indices) != manifest["frame_count"]:
            raise ValueError("Frame range does not match manifest frame count")
        for variant in ("person", "person-shadow"):
            writer = cv2.VideoWriter(
                str(output / f"{variant}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                manifest["fps"],
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError("Could not open MP4 writer")
            empty = 0
            elapsed = 0.0
            try:
                for index in indices:
                    key = f"{index:05d}"
                    frame = read_image(archive, manifest["frames"].format(index=index), cv2.IMREAD_COLOR)
                    mask = read_image(archive, manifest["person_masks"].format(index=index), cv2.IMREAD_UNCHANGED)
                    shadow = read_image(archive, manifest["shadow_masks"].format(index=index), cv2.IMREAD_UNCHANGED)
                    if frame is None or frame.shape != (height, width, 3):
                        raise ValueError(f"Frame {key}: unexpected frame size")
                    for layer in (mask, shadow):
                        if layer is None or layer.shape != (height, width) or not np.isin(layer, (0, 255)).all():
                            raise ValueError(f"Frame {key}: invalid mask")
                    if variant == "person-shadow":
                        mask = cv2.bitwise_or(mask, shadow)
                    started = perf_counter()
                    repaired = repair_frame(frame, mask, frame_id=key)
                    elapsed += perf_counter() - started
                    if repaired.shape != frame.shape or not np.array_equal(repaired[mask == 0], frame[mask == 0]):
                        raise RuntimeError(f"Frame {key}: unexpected changes outside mask")
                    empty += int(not mask.any())
                    writer.write(repaired)
            finally:
                writer.release()
            print(f"{variant}: {len(indices)} frames, {empty} empty masks, adapter {elapsed * 1000:.2f} ms")


if __name__ == "__main__":
    main()
