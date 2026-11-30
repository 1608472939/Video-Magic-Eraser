"""Extend a foot-contact seed through locally dark ground near foot level."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def extend_seed(frame, person, seed, dominant_side=False):
    y, x = np.nonzero(person)
    if not y.size or not seed.any():
        raise ValueError("person and contact seed must be nonempty")
    height = np.ptp(y) + 1
    bottom = np.quantile(y, 0.99)
    rows, cols = np.ogrid[:person.shape[0], :person.shape[1]]
    corridor = ((rows >= bottom - 0.09 * height) & (rows <= bottom + 0.17 * height)
                & (np.abs(cols - np.median(x)) <= 1.25 * height))
    gray = frame.convert("L")
    local_light = np.asarray(gray.filter(ImageFilter.RankFilter(25, 468)), dtype=float)
    dark = np.asarray(gray) <= 0.78 * local_light
    allowed = ((corridor & dark) | seed) & ~person
    reached = seed & allowed
    queue = deque(zip(*np.nonzero(reached)))
    while queue:
        row, col = queue.popleft()
        for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= r < allowed.shape[0] and 0 <= c < allowed.shape[1] and allowed[r, c] and not reached[r, c]:
                reached[r, c] = True
                queue.append((r, c))
    if not dominant_side:
        return reached

    # Compare the growth beyond the contact seed on each side.
    _, seed_x = np.nonzero(seed)
    left_growth = np.count_nonzero(reached & (cols < seed_x.min()))
    right_growth = np.count_nonzero(reached & (cols > seed_x.max()))
    if left_growth == right_growth:
        return reached
    center = np.median(seed_x)
    preferred = cols <= center if left_growth > right_growth else cols >= center
    return reached & (seed | preferred)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "person", "seed", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--dominant-side", action="store_true")
    args = parser.parse_args()
    with Image.open(args.frame) as frame, Image.open(args.person) as person, Image.open(args.seed) as seed:
        result = extend_seed(frame, np.asarray(person.convert("L")) > 0,
                             np.asarray(seed.convert("L")) > 0, args.dominant_side)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result.astype(np.uint8) * 255).save(args.output)
    print(f"Extended seed pixels: {result.sum()}")


if __name__ == "__main__":
    main()
