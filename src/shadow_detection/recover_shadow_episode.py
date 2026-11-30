"""Recover the first supported shadow episode after an existing track ends."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from select_delayed_seed import elevated_candidates, read_mask


def dilate(mask, radius):
    return np.asarray(Image.fromarray(mask).filter(ImageFilter.MaxFilter(2 * radius + 1)))


def recover(early, recent, people, existing, output):
    paths = sorted(existing.glob("[0-9]*.png"))
    if not paths or any(path.stem != f"{i:05d}" for i, path in enumerate(paths)):
        raise ValueError("existing track must provide consecutive masks starting at 00000")
    last_visible = max((i for i, path in enumerate(paths) if read_mask(path).any()), default=-1)
    if last_visible < 0:
        raise ValueError("existing track has no visible frames")

    masks = output / "masks"
    masks.mkdir(parents=True, exist_ok=False)
    previous = []
    started = False
    finished = False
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
        if i > last_visible and not finished:
            if supported.any():
                result = supported
                started = True
            elif started:
                finished = True
        Image.fromarray(result.astype(np.uint8) * 255).save(masks / path.name)
        stats.append((path.stem, int(old.sum()), int(supported.sum()), int(result.sum())))

    with (output / "stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "existing_pixels", "supported_pixels", "output_pixels"))
        writer.writerows(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "recent", "people", "existing", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    recover(args.early, args.recent, args.people, args.existing, args.output)


if __name__ == "__main__":
    main()
