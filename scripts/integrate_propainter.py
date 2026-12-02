"""Run the two A/B mask variants through member B's ProPainter benchmark."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import cv2

from scripts.integrate_repair import read_image, read_mask


def write_png(path, image):
    encoded, data = cv2.imencode(".png", image)
    if not encoded:
        raise OSError(f"cannot encode {path}")
    path.write_bytes(data.tobytes())


def expand_mask(mask, radius):
    if radius == 0:
        return mask
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask, kernel)


def prepare(frames, masks, workspace, variants=("person", "joint")):
    frame_dir = workspace / "frames"
    frame_dir.mkdir(parents=True)
    for variant in variants:
        (workspace / variant).mkdir()
    for path in frames:
        frame = read_image(path, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"cannot decode {path}")
        height, width = frame.shape[:2]
        pad_bottom, pad_right = -height % 8, -width % 8
        name = f"{path.stem}.png"
        padded = cv2.copyMakeBorder(frame, 0, pad_bottom, 0, pad_right, cv2.BORDER_REFLECT_101)
        write_png(frame_dir / name, padded)
        for variant in variants:
            mask = read_mask(masks / variant, path.stem, (height, width))
            padded = cv2.copyMakeBorder(mask, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=0)
            write_png(workspace / variant / name, padded)


def export_video(frames, masks, repaired_frames, output, fps):
    first = read_image(frames[0], cv2.IMREAD_COLOR)
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise OSError(f"cannot open {output}")
    try:
        for index, path in enumerate(frames):
            original = read_image(path, cv2.IMREAD_COLOR)
            repaired = read_image(repaired_frames / f"{index:04d}.png", cv2.IMREAD_COLOR)
            if repaired is None or repaired.shape[:2] != (height + (-height % 8), width + (-width % 8)):
                raise ValueError(f"unexpected ProPainter frame size at {index}")
            mask = read_mask(masks, path.stem, (height, width)) == 255
            original[mask] = repaired[:height, :width][mask]
            writer.write(original)
    finally:
        writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "masks", "propainter", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    frames = sorted(path for path in args.frames.glob("*.jpg") if path.stem.isdecimal())
    if args.fps <= 0 or not frames or any(path.stem != f"{i:05d}" for i, path in enumerate(frames)):
        parser.error("expected a positive frame rate and consecutive five-digit JPEGs")
    benchmark = Path(__file__).with_name("benchmark_propainter.py").resolve()
    workspace = args.output.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    inputs = workspace / "inputs"
    prepare(frames, args.masks, inputs)
    env = os.environ.copy()
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in env["PYTHONPATH"].split(os.pathsep))
    for variant in ("person", "joint"):
        result = workspace / variant
        log = workspace / f"{variant}.log"
        command = [
            sys.executable, str(benchmark), "--video", str(inputs / "frames"),
            "--mask", str(inputs / variant), "--output", str(result),
            "--save_fps", str(args.fps), "--fp16", "--subvideo_length", "24",
            "--mask_dilation", "0", "--save_frames",
        ]
        with log.open("w", encoding="utf-8") as stream:
            status = subprocess.run(command, cwd=args.propainter.resolve(), env=env,
                                    stdout=stream, stderr=subprocess.STDOUT, check=False)
        if status.returncode:
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]),
                  file=sys.stderr)
            raise subprocess.CalledProcessError(status.returncode, command)
        export_video(frames, args.masks / variant, result / "frames" / "frames",
                     workspace / f"{variant}.mp4", args.fps)
        print(f"{variant}: wrote {len(frames)} original-size frames ({log})", flush=True)


if __name__ == "__main__":
    main()
