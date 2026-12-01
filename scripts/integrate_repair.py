"""Run member B's repair and optional fusion on aligned member A inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts.temporal_fixture import reset_reason
from src.inpainting.opencv_adapter import repair_frame
from src.optical_flow.farneback import align_history, bidirectional_flow
from src.temporal_consistency.fusion import fuse_scores


def read_image(path, mode):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), mode)


def read_mask(folder, stem, shape):
    path = folder / f"{stem}.png"
    mask = read_image(path, cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != shape or mask.dtype != np.uint8 or not np.isin(mask, (0, 255)).all():
        raise ValueError(f"{path} must be a matching binary uint8 mask")
    return mask


def run(frames_dir, people, shadows, output, fps, temporal):
    frames = sorted(path for path in frames_dir.glob("*.jpg") if path.stem.isdecimal())
    if not frames or any(path.stem != f"{index:05d}" for index, path in enumerate(frames)):
        raise ValueError("expected consecutive five-digit JPEG frames starting at 00000")
    expected = {path.stem for path in frames}
    for folder in (people, shadows):
        if {path.stem for path in folder.glob("[0-9]*.png")} != expected:
            raise ValueError(f"{folder} mask frame numbers do not match the input frames")
    first = read_image(frames[0], cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"cannot decode {frames[0]}")
    height, width = first.shape[:2]
    modes = ("fixed", "adaptive") if temporal else ()
    variants = ["person", "joint", *(f"joint-{mode}" for mode in modes)]
    output.mkdir(parents=True, exist_ok=False)
    measures = {name: {"empty_masks": 0, "repair_ms": 0.0, "extra_shadow_pixels": 0,
                       "removed_shadow_pixels": 0} for name in variants}
    writers = {}
    previous = None
    history = {}
    shadow_frames = 0
    try:
        for name in variants:
            (output / "masks" / name).mkdir(parents=True)
            writer = cv2.VideoWriter(str(output / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (width, height))
            writers[name] = writer
            if not writer.isOpened():
                raise RuntimeError(f"cannot open {name}.mp4")
        for path in frames:
            frame = read_image(path, cv2.IMREAD_COLOR)
            if frame is None or frame.shape != first.shape:
                raise ValueError(f"unexpected frame size at {path.name}")
            person = read_mask(people, path.stem, (height, width))
            shadow = read_mask(shadows, path.stem, (height, width))
            shadow_frames += int(np.any((shadow == 255) & (person == 0)))
            masks = {"person": person, "joint": person | shadow}
            if modes:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                current = shadow.astype(np.float32) / 255.0
                if previous is not None:
                    forward, backward = bidirectional_flow(previous, gray)
                for mode in modes:
                    result = current
                    if previous is not None:
                        aligned, valid, confidence = align_history(history[mode], previous, gray,
                                                                  forward, backward)
                        result = fuse_scores(current, aligned, valid, confidence, mode=mode,
                                             weight=0.65, reset=bool(reset_reason(valid, current)))
                    history[mode] = result
                    foreground = result >= 0.5
                    name = f"joint-{mode}"
                    measures[name]["extra_shadow_pixels"] += int((foreground & (shadow == 0)).sum())
                    measures[name]["removed_shadow_pixels"] += int((~foreground & (shadow == 255)).sum())
                    masks[name] = person | (foreground.astype(np.uint8) * 255)
                    if not shadow.any() and not np.array_equal(masks[name], person):
                        raise RuntimeError(f"{path.stem}: shadow-absent reset retained old pixels")
                previous = gray
            for name, mask in masks.items():
                started = perf_counter()
                repaired = repair_frame(frame, mask, frame_id=path.stem)
                measures[name]["repair_ms"] += (perf_counter() - started) * 1000
                if not np.array_equal(repaired[mask == 0], frame[mask == 0]):
                    raise RuntimeError(f"{path.stem} {name}: repair changed pixels outside the mask")
                measures[name]["empty_masks"] += int(not mask.any())
                if not cv2.imwrite(str(output / "masks" / name / f"{path.stem}.png"), mask):
                    raise OSError(f"could not save {name} mask {path.stem}")
                writers[name].write(repaired)
    finally:
        for writer in writers.values():
            writer.release()
    report = {"frame_count": len(frames), "width": width, "height": height, "fps": fps,
              "frames_where_shadow_extends_person_mask": shadow_frames,
              "fusion_input": "binary shadow masks mapped to 0/1" if temporal else None,
              "variants": measures}
    (output / "stats.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "people", "shadows", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fps", type=float, default=12)
    parser.add_argument("--temporal", action="store_true", help="Also test fixed and adaptive shadow fusion")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("expected positive fps")
    run(args.frames, args.people, args.shadows, args.output, args.fps, args.temporal)


if __name__ == "__main__":
    main()
