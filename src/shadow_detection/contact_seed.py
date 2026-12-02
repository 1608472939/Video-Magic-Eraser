"""Build a conservative first-frame shadow seed from a target mask."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .geometry_trial import shadow_candidate
else:
    from geometry_trial import shadow_candidate


def contact_seed(frame, person):
    y, x = np.nonzero(person)
    if not y.size:
        raise ValueError("target mask is empty")
    height = np.ptp(y) + 1
    bottom = np.quantile(y, 0.99)
    feet = x[y >= bottom - 0.08 * height]
    left, right = np.quantile(feet, [0.10, 0.90])
    rows, cols = np.ogrid[:person.shape[0], :person.shape[1]]
    band = ((rows >= bottom - 0.08 * height) & (rows <= bottom + 0.07 * height)
            & (cols >= left - 0.07 * height) & (cols <= right + 0.07 * height))
    return shadow_candidate(frame, person) & band


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path)
    parser.add_argument("person_mask", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with Image.open(args.frame) as frame, Image.open(args.person_mask) as person:
        seed = contact_seed(frame, np.asarray(person.convert("L")) > 0)
    if not seed.any():
        parser.error("no contact shadow candidate found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(seed.astype(np.uint8) * 255).save(args.output)
    print(f"Seed pixels: {seed.sum()}")


if __name__ == "__main__":
    main()
