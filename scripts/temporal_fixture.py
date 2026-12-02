"""Run three fusion modes on the left-shadow fixture and export paired inputs."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from scripts.opencv_fixture import read_image
from src.inpainting.opencv_adapter import repair_frame
from src.optical_flow.farneback import align_history, bidirectional_flow
from src.temporal_consistency.fusion import fuse_scores


def reset_reason(valid, current):
    if valid.mean() < 0.35:
        return "low_overlap"
    if not np.any(current >= 0.5):
        return "shadow_absent"
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--scores", type=Path, help="Frame-indexed float32 NPY files in [0, 1]")
    inputs.add_argument("--binary-proxy", action="store_true")
    args = parser.parse_args()
    output = Path("artifacts/temporal") / ("binary-proxy" if args.binary_proxy else "float-scores")
    modes = ("off", "fixed", "adaptive")
    output.mkdir(parents=True, exist_ok=True)
    for folder in ["frames", *modes]:
        (output / folder).mkdir(exist_ok=True)
    rows = []
    previous = None
    states = {}
    with ZipFile("tests/fixtures/left-shadow-integration.zip") as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for index in range(manifest["first_index"], manifest["last_index"] + 1):
            key = f"{index:05d}"
            frame = read_image(archive, manifest["frames"].format(index=index), cv2.IMREAD_COLOR)
            person = read_image(archive, manifest["person_masks"].format(index=index), cv2.IMREAD_GRAYSCALE)
            shadow = read_image(archive, manifest["shadow_masks"].format(index=index), cv2.IMREAD_GRAYSCALE)
            current = shadow.astype(np.float32) / 255 if args.binary_proxy else np.load(args.scores / f"{key}.npy")
            if current.shape != shadow.shape or current.dtype != np.float32 or not np.all((current >= 0) & (current <= 1)):
                raise ValueError(f"Frame {key}: invalid score array")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            started = perf_counter()
            if previous is not None:
                forward, backward = bidirectional_flow(previous, gray)
            flow_ms = (perf_counter() - started) * 1000
            if not cv2.imwrite(str(output / "frames" / f"{key}.png"), frame):
                raise OSError(f"Could not write frame {key}")
            for mode in modes:
                started = perf_counter()
                coverage, difference = None, None
                reason = "first_frame"
                result = current.copy()
                if previous is not None:
                    aligned, valid, confidence = align_history(states[mode], previous, gray, forward, backward)
                    coverage = float(valid.mean())
                    reason = reset_reason(valid, current)
                    result = fuse_scores(current, aligned, valid, confidence, mode=mode, weight=0.65, reset=bool(reason))
                    if valid.any():
                        difference = float(np.abs(result - aligned)[valid].mean())
                states[mode] = result
                shadow_pixels = result >= 0.5
                extra = int(np.count_nonzero(shadow_pixels & (current < 0.5)))
                mask = cv2.bitwise_or(person, shadow_pixels.astype(np.uint8) * 255)
                fusion_ms = (perf_counter() - started) * 1000
                started = perf_counter()
                repair_frame(frame, mask, frame_id=key)
                repair_ms = (perf_counter() - started) * 1000
                if not cv2.imwrite(str(output / mode / f"{key}.png"), mask):
                    raise OSError(f"Could not write {mode} mask {key}")
                rows.append(dict(frame=key, mode=mode, coverage=coverage, temporal_mae=difference,
                                 reset=reason, extra_shadow_pixels=extra, flow_ms=flow_ms,
                                 fusion_ms=fusion_ms, opencv_ms=repair_ms))
            previous = gray
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
