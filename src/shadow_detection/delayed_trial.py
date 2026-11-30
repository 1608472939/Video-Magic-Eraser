"""Find newly darkened areas after aligning a short background reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def align(reference, current, blocked, fine=False):
    height, width = current.shape
    shifts = range(-8, 9, 2)
    area = np.s_[8:height-8:2, 8:width-8:2]

    def cost(dy, dx):
        shifted = np.s_[8+dy:height-8+dy:2, 8+dx:width-8+dx:2]
        valid = ~(blocked[area] | reference[1][shifted])
        if not valid.any():
            return float("inf"), dy, dx
        error = np.abs(current[area] - reference[0][shifted])[valid]
        return float(np.minimum(error, 30).mean()), dy, dx

    best = (float("inf"), 0, 0)
    for dy in shifts:
        for dx in shifts:
            trial = cost(dy, dx)
            if np.isfinite(trial[0]):
                best = min(best, trial)
    if fine and np.isfinite(best[0]):
        _, dy, dx = best
        best = min(best, *(cost(y, x) for y in range(max(-8, dy-1), min(8, dy+1)+1)
                          for x in range(max(-8, dx-1), min(8, dx+1)+1)))
    _, dy, dx = best
    gray = np.roll(reference[0], (-dy, -dx), axis=(0, 1))
    unavailable = np.roll(reference[1], (-dy, -dx), axis=(0, 1)).copy()
    unavailable[:8] = unavailable[-8:] = unavailable[:, :8] = unavailable[:, -8:] = True
    return gray, unavailable


def align_tiles(reference, current, blocked, fine=False):
    """Align overlapping neighborhoods and transfer only their central tiles."""
    height, width = current.shape
    aligned = np.empty_like(current)
    invalid = np.ones_like(blocked)
    for top in range(0, height, 48):
        for left in range(0, width, 48):
            bottom, right = min(top + 48, height), min(left + 48, width)
            y0, x0 = max(0, top - 16), max(0, left - 16)
            patch = np.s_[y0:min(height, bottom + 16), x0:min(width, right + 16)]
            center = np.s_[top-y0:bottom-y0, left-x0:right-x0]
            tile = np.s_[top:bottom, left:right]
            bg, missing = align((reference[0][patch], reference[1][patch]),
                                current[patch], blocked[patch], fine)
            aligned[tile] = bg[center]
            invalid[tile] = missing[center]
    return aligned, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "people", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--near-edge", action="store_true",
                        help="Try a smaller exclusion margin and weaker darkening threshold")
    local = parser.add_mutually_exclusive_group()
    local.add_argument("--local-reference", action="store_true",
                       help="Align local tiles against the first four frames")
    local.add_argument("--recent-local", action="store_true",
                       help="Align local tiles against the previous four frames")
    parser.add_argument("--min-relative-row", type=float, default=0.35,
                        help="Top of search relative to the height of the target mask")
    parser.add_argument("--fine-align", action="store_true",
                        help="Refine the best coarse shift with one-pixel offsets")
    parser.add_argument("--preserve-thin", action="store_true",
                        help="Keep raw darkening votes before morphological opening")
    args = parser.parse_args()
    if not 0 <= args.min_relative_row <= 1:
        parser.error("minimum relative row must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    stats = []
    for path in sorted(args.frames.glob("*.jpg")):
        frame = Image.open(path).convert("RGB")
        gray = np.asarray(frame.convert("L"), dtype=np.float32)
        with Image.open(args.people / f"{path.stem}.png") as mask:
            person = np.asarray(mask.convert("L")) > 0
        blocked = np.asarray(Image.fromarray(person).filter(ImageFilter.MaxFilter(3 if args.near_edge else 9)))
        y, x = np.where(person)
        result = np.zeros_like(person)
        if history and x.size:
            rows, cols = np.ogrid[:gray.shape[0], :gray.shape[1]]
            h = np.ptp(y) + 1
            search = ((rows >= y.min() + args.min_relative_row*h) & (rows <= y.max() + 0.15*h)
                      & (cols >= x.min() - 0.8*h) & (cols <= x.max() + 0.8*h))
            votes = np.zeros_like(gray, dtype=np.uint8)
            references = history[:4] if args.local_reference else history[-4:]
            align_background = align_tiles if args.local_reference or args.recent_local else align
            delta, ratio = (9, 0.92) if args.near_edge else (16, 0.84)
            for ref in references:
                background, invalid = align_background(ref, gray, blocked, args.fine_align)
                votes += (~invalid & (background - gray > delta) & (gray < ratio*background))
            result = search & ~blocked & (votes >= min(2, len(history)))
            if not args.preserve_thin:
                result = np.asarray(Image.fromarray(result).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3)))
        history.append((gray, blocked))
        mask = Image.fromarray(result.astype(np.uint8) * 255)
        mask.save(args.output / f"{path.stem}.png")
        if int(path.stem) in {0, 6, 10, 16, 32, 64}:
            tint = Image.blend(frame, Image.new("RGB", frame.size, "lime"), 0.55)
            Image.composite(tint, frame, mask).save(args.output / f"preview-{path.stem}.jpg")
        stats.append({"frame": int(path.stem), "pixels": int(result.sum())})
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
