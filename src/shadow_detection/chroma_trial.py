"""Compare road pixels with brighter neighbors of similar RGB chromaticity."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


MIN_LIGHT_RATIO = 0.42
MAX_LIGHT_RATIO = 0.83
MAX_CHROMA_DISTANCE = 0.065
MIN_REFERENCE_VOTES = 3


def detect(rgb, person):
    """Return candidates with plausible multiplicative attenuation near the feet."""
    height, width = person.shape
    rows, columns = np.nonzero(person)
    if not rows.size:
        return np.zeros_like(person)
    foot_y = int(np.percentile(rows, 99))
    lower_body = rows >= foot_y - max(4, (foot_y - rows.min()) // 7)
    foot_left, foot_right = np.percentile(columns[lower_body], [5, 95])
    yy, xx = np.ogrid[:height, :width]
    search = (
        (yy >= foot_y - height * 0.055)
        & (yy <= foot_y + height * 0.15)
        & (xx >= foot_left - width * 0.19)
        & (xx <= foot_right + width * 0.34)
        & ~person
    )

    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    chroma = rgb / np.maximum(rgb.sum(axis=2, keepdims=True), 1)
    votes = np.zeros(person.shape, dtype=np.uint8)
    for dy in (-16, -8, 0, 8, 16):
        for dx in (-16, -8, 0, 8, 16):
            if dx == dy == 0:
                continue
            ref_y = yy + dy
            ref_x = xx + dx
            valid = (ref_y >= 0) & (ref_y < height) & (ref_x >= 0) & (ref_x < width)
            ref = (ref_y.clip(0, height - 1), ref_x.clip(0, width - 1))
            ratio = luma / np.maximum(luma[ref], 1)
            color_distance = np.linalg.norm(chroma - chroma[ref], axis=2)
            votes += (
                valid & ~person[ref]
                & (ratio >= MIN_LIGHT_RATIO) & (ratio <= MAX_LIGHT_RATIO)
                & (color_distance <= MAX_CHROMA_DISTANCE)
            )
    return search & (votes >= MIN_REFERENCE_VOTES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("person_masks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    mask_dir = args.output / "masks"
    preview_dir = args.output / "previews"
    mask_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    frames = sorted(args.frames.glob("*.jpg"))
    if not frames:
        parser.error("frames directory contains no JPG files")
    counts = {}
    for path in frames:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        with Image.open(args.person_masks / f"{path.stem}.png") as image:
            person = np.asarray(image.convert("L")) > 0
        if person.shape != rgb.shape[:2]:
            parser.error(f"frame and mask dimensions differ at {path.stem}")
        candidate = detect(rgb, person)
        Image.fromarray(candidate.astype(np.uint8) * 255).save(mask_dir / f"{path.stem}.png")
        rgb[person] = 0.70 * rgb[person] + 0.30 * np.array([30, 255, 30])
        rgb[candidate] = 0.55 * rgb[candidate] + 0.45 * np.array([0, 220, 255])
        Image.fromarray(rgb.astype(np.uint8)).save(preview_dir / f"{path.stem}.png")
        counts[path.stem] = int(candidate.sum())

    parameters = {
        "light_ratio": [MIN_LIGHT_RATIO, MAX_LIGHT_RATIO],
        "maximum_chromaticity_distance": MAX_CHROMA_DISTANCE,
        "minimum_reference_votes": MIN_REFERENCE_VOTES,
        "reference_offsets_px": [-16, -8, 0, 8, 16],
        "search_y_offsets_frame_height": [-0.055, 0.15],
        "search_x_offsets_frame_width": [-0.19, 0.34],
        "candidate_pixels": counts,
    }
    (args.output / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
