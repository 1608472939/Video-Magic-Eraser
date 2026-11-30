"""Estimate shadow candidates using the person's lower silhouette and local darkness."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


PARAMETERS = {
    "foot_band_fraction": 0.12,
    "horizontal_reach_fraction": 0.57,
    "downward_reach_fraction": 0.30,
    "upward_reach_fraction": 0.08,
    "background_window": 21,
    "background_quantile": 0.70,
    "minimum_darkness": 0.18,
    "geometry_penalty": 0.14,
    "person_exclusion_margin": 1,
}


def shadow_candidate(frame: Image.Image, person: np.ndarray) -> np.ndarray:
    """Return the thresholded candidate for one frame."""
    y, x = np.nonzero(person)
    if len(y) == 0:
        return np.zeros_like(person)

    params = PARAMETERS
    height = max(int(y.max() - y.min() + 1), 1)
    y_bottom = float(np.quantile(y, 0.99))
    bottom_band = y >= y_bottom - height * params["foot_band_fraction"]
    foot_x = np.quantile(x[bottom_band], [0.15, 0.5, 0.85])
    rows, cols = np.indices(person.shape)
    dy = rows - y_bottom
    dx = np.abs(cols[..., None] - foot_x).min(axis=-1)
    horizontal = dx / max(height * params["horizontal_reach_fraction"], 1)
    vertical_reach = np.where(dy < 0, params["upward_reach_fraction"], params["downward_reach_fraction"])
    vertical = dy / np.maximum(height * vertical_reach, 1)
    distance = np.hypot(horizontal, vertical)

    luminance = frame.convert("L")
    window = params["background_window"]
    rank = round((window**2 - 1) * params["background_quantile"])
    reference = np.asarray(luminance.filter(ImageFilter.RankFilter(window, rank)), dtype=np.float32)
    darkness = (reference - np.asarray(luminance)) / np.maximum(reference, 32)
    exclusion = np.asarray(
        Image.fromarray(person).filter(ImageFilter.MaxFilter(1 + 2 * params["person_exclusion_margin"]))
    )
    cutoff = params["minimum_darkness"] + params["geometry_penalty"] * distance
    return (distance <= 1) & (darkness >= cutoff) & ~exclusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("person_masks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.frames.glob("*.jpg"))
    if not paths:
        parser.error("no JPEG frames found")
    masks_dir = args.output / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for index, path in enumerate(paths):
        with Image.open(path) as source, Image.open(args.person_masks / (path.stem + ".png")) as person_image:
            frame = source.convert("RGB")
            person = np.asarray(person_image.convert("L")) > 0
            candidate = shadow_candidate(frame, person)
            counts[path.stem] = int(candidate.sum())
            mask = Image.fromarray(candidate.astype(np.uint8) * 255)
            mask.save(masks_dir / (path.stem + ".png"))
            if index in {0, len(paths) // 2, len(paths) - 1}:
                overlay = Image.blend(frame, Image.new("RGB", frame.size, (0, 220, 255)), 0.65)
                Image.composite(overlay, frame, mask).save(args.output / ("preview-" + path.stem + ".png"))
    (args.output / "parameters.json").write_text(json.dumps(PARAMETERS, indent=2) + "\n", encoding="utf-8")
    (args.output / "counts.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
