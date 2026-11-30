"""Recover the first supported shadow episode after an existing track ends."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from select_delayed_seed import elevated_candidates, read_mask


def dilate(mask, radius):
    return np.asarray(Image.fromarray(mask).filter(ImageFilter.MaxFilter(2 * radius + 1)))


def recover(early, recent, people, existing, output, follow_radius=None, split_confidence=False):
    paths = sorted(existing.glob("[0-9]*.png"))
    if not paths or any(path.stem != f"{i:05d}" for i, path in enumerate(paths)):
        raise ValueError("existing track must provide consecutive masks starting at 00000")
    last_visible = max((i for i, path in enumerate(paths) if read_mask(path).any()), default=-1)
    if last_visible < 0:
        raise ValueError("existing track has no visible frames")

    masks = output / "masks"
    masks.mkdir(parents=True, exist_ok=False)
    if split_confidence:
        (output / "uncertain").mkdir()
    previous = []
    started = False
    finished = False
    anchor = None
    stats = []
    for i, path in enumerate(paths):
        old = read_mask(path)
        initial = read_mask(early / path.name)
        latest = read_mask(recent / path.name)
        person = read_mask(people / path.name)
        if not old.shape == initial.shape == latest.shape == person.shape:
            raise ValueError(f"mask size mismatch at frame {path.stem}")

        candidates = elevated_candidates(initial & dilate(latest, 2), person)
        supported = np.zeros_like(old)
        for candidate in candidates:
            minimum_overlap = max(6, 0.30 * np.count_nonzero(candidate))
            if any(np.count_nonzero(candidate & prior) >= minimum_overlap for prior in previous):
                supported |= candidate
        previous = [dilate(candidate, 3) for candidate in candidates]

        result = old
        uncertain = np.zeros_like(old)
        if i > last_visible and not finished:
            if anchor is not None and follow_radius is not None:
                supported &= dilate(anchor, follow_radius)
            if supported.any():
                anchor = supported
                started = True
                result = supported
                if split_confidence:
                    result = supported & latest
                    uncertain = supported & ~latest
            elif started:
                finished = True
        Image.fromarray(result.astype(np.uint8) * 255).save(masks / path.name)
        if split_confidence:
            Image.fromarray(uncertain.astype(np.uint8) * 255).save(output / "uncertain" / path.name)
        stats.append((path.stem, int(old.sum()), int(supported.sum()), int(result.sum()), int(uncertain.sum())))

    with (output / "stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "existing_pixels", "supported_pixels", "output_pixels", "uncertain_pixels"))
        writer.writerows(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "recent", "people", "existing", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--follow-radius", type=int,
                        help="Restrict continued recovery to this many pixels from the previous accepted area")
    parser.add_argument("--split-confidence", action="store_true",
                        help="Keep same-pixel agreement and save nearby-only support separately")
    args = parser.parse_args()
    if args.follow_radius is not None and args.follow_radius <= 0:
        parser.error("follow radius must be positive")
    recover(args.early, args.recent, args.people, args.existing, args.output,
            args.follow_radius, args.split_confidence)


if __name__ == "__main__":
    main()
