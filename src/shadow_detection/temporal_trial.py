"""Estimate shadow candidates from brighter, color-consistent temporal samples."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def align_to_first(frames):
    """Fit small global translations using the textured upper half."""
    height, width = frames.shape[1:3]
    gray = frames.mean(axis=3)
    offsets = [(0, 0)]
    for previous, frame in zip(gray[:-1], gray[1:]):
        reference = previous[12:height // 2:3, 12:width - 12:3]
        best = (float("inf"), 0, 0)
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                patch = frame[12 + dy:height // 2 + dy:3, 12 + dx:width - 12 + dx:3]
                error = np.minimum(np.abs(patch - reference), 40).mean()
                best = min(best, (error, dy, dx))
        prev_dy, prev_dx = offsets[-1]
        _, dy, dx = best
        offsets.append((prev_dy + dy, prev_dx + dx))
    return offsets


def shift(image, dy, dx, fill):
    height, width = image.shape[:2]
    shifted = np.full_like(image, fill)
    if abs(dy) >= height or abs(dx) >= width:
        return shifted
    src_y, dst_y = max(0, -dy), max(0, dy)
    src_x, dst_x = max(0, -dx), max(0, dx)
    extent_y, extent_x = height - abs(dy), width - abs(dx)
    shifted[dst_y:dst_y + extent_y, dst_x:dst_x + extent_x] = image[
        src_y:src_y + extent_y, src_x:src_x + extent_x
    ]
    return shifted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("person_masks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--darkening", type=float, default=0.17)
    parser.add_argument("--chroma-distance", type=float, default=0.07)
    parser.add_argument("--ground-radius", type=int, default=46)
    args = parser.parse_args()
    paths = sorted(args.frames.glob("*.jpg"))
    frames = np.array([np.asarray(Image.open(path).convert("RGB")) for path in paths], dtype=np.float32)
    people = np.array([np.asarray(Image.open(args.person_masks / (path.stem + ".png")).convert("L")) > 0 for path in paths])
    offsets = align_to_first(frames)
    aligned = np.stack([
        shift(np.where(person[..., None], np.nan, frame), -dy, -dx, np.nan)
        for frame, person, (dy, dx) in zip(frames, people, offsets)
    ])
    luma = aligned.mean(axis=3)
    # Select the RGB color of the 75th-percentile valid observation.
    valid_count = np.isfinite(luma).sum(axis=0)
    order = np.argsort(np.where(np.isfinite(luma), luma, np.inf), axis=0)
    rank = np.maximum(0, (0.75 * (valid_count - 1)).astype(int))
    row, col = np.indices(frames.shape[1:3])
    background = aligned[order[rank, row, col], row, col]
    background[valid_count < 5] = np.nan
    output_masks = args.output / "masks"
    output_masks.mkdir(parents=True, exist_ok=True)
    counts = {}
    for path, frame, person, (dy, dx) in zip(paths, frames, people, offsets):
        reference = shift(background, dy, dx, np.nan)
        brightness = frame.mean(axis=2)
        ref_brightness = reference.mean(axis=2)
        chroma = frame / np.maximum(frame.sum(axis=2, keepdims=True), 1)
        ref_chroma = reference / np.maximum(reference.sum(axis=2, keepdims=True), 1)
        color_error = np.linalg.norm(chroma - ref_chroma, axis=2)
        foot_rows, foot_cols = person.nonzero()
        ground = np.zeros(person.shape, dtype=bool)
        if foot_rows.size:
            bottom = foot_rows.max()
            low_cols = foot_cols[foot_rows >= bottom - 8]
            horizontal = np.maximum(low_cols.min() - col, col - low_cols.max())
            ground = (
                (row >= bottom - 14)
                & (row <= bottom + 26)
                & (horizontal <= args.ground_radius)
            )
        candidate = (
            ground & ~person & (ref_brightness - brightness > 15)
            & (brightness < ref_brightness * (1 - args.darkening))
            & (color_error < args.chroma_distance)
        )
        mask = Image.fromarray(candidate.astype(np.uint8) * 255)
        mask = mask.filter(ImageFilter.MedianFilter(3))
        candidate = (np.asarray(mask) > 0) & ~person
        Image.fromarray(candidate.astype(np.uint8) * 255).save(output_masks / (path.stem + ".png"))
        overlay = frame.copy()
        overlay[candidate] = 0.48 * frame[candidate] + 0.52 * np.array([0, 255, 255])
        Image.fromarray(overlay.astype(np.uint8)).save(args.output / ("preview-" + path.stem + ".png"))
        counts[path.stem] = int(candidate.sum())
    parameters = {
        "darkening": args.darkening,
        "chroma_distance": args.chroma_distance,
        "ground_radius": args.ground_radius,
        "alignment_offsets_yx": offsets,
        "candidate_pixels": counts,
    }
    (args.output / "parameters.json").write_text(json.dumps(parameters, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
