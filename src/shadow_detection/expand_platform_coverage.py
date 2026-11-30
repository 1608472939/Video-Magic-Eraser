"""Refine active platform masks with evidence from later, aligned frames."""

import argparse
from collections import deque
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from delayed_trial import align_tiles
from recover_shadow_episode import dilate
from select_delayed_seed import read_mask


def later_support(current, person, references):
    votes = np.zeros_like(current, dtype=np.uint8)
    stable = np.zeros_like(votes)
    for reference in references:
        background, unavailable = align_tiles(reference, current, person, fine=True)
        valid = ~(unavailable | person)
        votes += valid & (background - current > 9) & (current < 0.92 * background)
        floor = np.asarray(Image.fromarray(background.astype(np.uint8)).filter(ImageFilter.MinFilter(3)),
                           dtype=np.float32)
        stable += valid & (floor - current > 7) & (current < 0.95 * floor)
    return votes >= 2, stable >= 2


def upper_context(anchor, previous, radius):
    if len(previous) < 2 or not all(mask.any() for mask in previous):
        return np.zeros_like(anchor)
    rows = np.nonzero(anchor)[0]
    previous_top = max(np.quantile(np.nonzero(mask)[0], 0.10) for mask in previous)
    if np.quantile(rows, 0.10) - previous_top < 6:
        return np.zeros_like(anchor)
    higher = np.arange(anchor.shape[0])[:, None] < rows.min() - radius
    return higher & dilate(previous[0], radius) & dilate(previous[1], radius)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "people", "early", "core", "uncertain", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--anchor-radius", type=int, default=10)
    parser.add_argument("--support-radius", type=int, default=3)
    parser.add_argument("--recover-thin", action="store_true",
                        help="Allow future-supported fine edges within two pixels of the anchor")
    parser.add_argument("--close-gaps", action="store_true",
                        help="Bridge small gaps without extending beyond the allowed platform neighborhood")
    parser.add_argument("--retain-upper", action="store_true",
                        help="Recover supported upper pixels when the late platform anchor drops")
    args = parser.parse_args()
    if args.anchor_radius < 0 or args.support_radius < 0:
        parser.error("radii must be nonnegative")
    frames = sorted(args.frames.glob("*.jpg"))
    if not frames or any(path.stem != f"{i:05d}" for i, path in enumerate(frames)):
        parser.error("expected consecutive five-digit JPEG frame names")
    observations = []
    for frame in frames:
        with Image.open(frame) as image:
            gray = np.asarray(image.convert("L"), dtype=np.float32)
        foreground = read_mask(args.people / f"{frame.stem}.png")
        if gray.shape != foreground.shape:
            raise ValueError(f"person mask size differs at {frame.stem}")
        observations.append((gray, dilate(foreground, 1)))

    masks = args.output / "masks"
    additions = args.output / "added"
    masks.mkdir(parents=True, exist_ok=False)
    additions.mkdir()
    stats = []
    history = deque(maxlen=2)
    for index, frame in enumerate(frames):
        name = f"{frame.stem}.png"
        current, person = observations[index]
        core = read_mask(args.core / name)
        uncertain = read_mask(args.uncertain / name)
        early = read_mask(args.early / name)
        if not core.shape == uncertain.shape == early.shape == current.shape:
            raise ValueError(f"background evidence or platform mask size differs at {frame.stem}")
        anchor = core | uncertain
        added = np.zeros_like(core)
        gap_pixels = 0
        upper_pixels = 0
        if anchor.any():
            future, stable = later_support(current, person, observations[index + 4:index + 9])
            nearby = dilate(anchor, args.anchor_radius)
            supported = (early & dilate(future, args.support_radius)) | stable
            if args.recover_thin:
                supported |= future & dilate(anchor, 2)
            added = nearby & ~person & ~core & supported
            if args.close_gaps:
                expanded = core | added
                radius = min(3, max(1, int(np.sqrt(expanded.sum()) / 6)))
                closed = np.asarray(Image.fromarray(dilate(expanded, radius)).filter(
                    ImageFilter.MinFilter(2 * radius + 1)))
                gaps = closed & nearby & ~person & ~expanded
                added |= gaps
                gap_pixels = int(gaps.sum())
            if args.retain_upper and uncertain.any():
                higher = upper_context(anchor, history, args.anchor_radius)
                restored = higher & ~person & (stable | (early & future))
                added |= restored
                upper_pixels = int(restored.sum())
        if args.retain_upper:
            history.append(anchor)
        Image.fromarray((core | added).astype(np.uint8) * 255).save(masks / name)
        Image.fromarray(added.astype(np.uint8) * 255).save(additions / name)
        stats.append((frame.stem, int(core.sum()), int(added.sum()), gap_pixels, upper_pixels))

    with (args.output / "stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "core_pixels", "added_pixels", "gap_pixels", "upper_tail_pixels"))
        writer.writerows(stats)


if __name__ == "__main__":
    main()
