"""Select an elevated shadow seed when a nearby dark region persists."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def components(mask):
    remaining = set(zip(*np.nonzero(mask)))
    while remaining:
        pixels = [remaining.pop()]
        for y, x in pixels:
            for point in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if point in remaining:
                    remaining.remove(point)
                    pixels.append(point)
        yield np.asarray(pixels)


def elevated_candidates(evidence, person, height_range=(0.45, 0.85)):
    rows = np.nonzero(person)[0]
    if not rows.size:
        return []
    top = rows.min()
    height = np.ptp(rows) + 1
    candidates = []
    for pixels in components(evidence & ~person):
        if len(pixels) < max(12, 0.0008 * height**2):
            continue
        y, x = pixels.T
        relative_height = (np.median(y) - top) / height
        if height_range[0] <= relative_height <= height_range[1]:
            candidate = np.zeros_like(evidence)
            candidate[y, x] = True
            candidates.append(candidate)
    return candidates


def select_seed(evidence_dir, people_dir, height_range=(0.45, 0.85)):
    paths = sorted(evidence_dir.glob("[0-9]*.png"))
    if not paths or any(path.stem != f"{index:05d}" for index, path in enumerate(paths)):
        raise ValueError("evidence must contain consecutive five-digit frame masks starting at 00000")
    previous = []
    trace = []
    for index, path in enumerate(paths):
        evidence = read_mask(path)
        person = read_mask(people_dir / path.name)
        if evidence.shape != person.shape:
            raise ValueError(f"evidence and person mask sizes differ at frame {path.stem}")
        candidates = elevated_candidates(evidence, person, height_range)
        matches = []
        for candidate in candidates:
            area = int(candidate.sum())
            for prior, prior_area in previous:
                overlap = int(np.count_nonzero(candidate & prior))
                if overlap >= 0.30 * min(area, prior_area):
                    matches.append((overlap, area, candidate))
        trace.append({"frame": path.stem, "candidates": len(candidates), "matches": len(matches)})
        if matches:
            _, area, mask = max(matches, key=lambda match: match[:2])
            return mask, {"prompt_frame": index, "frame": path.stem, "seed_pixels": area, "trace": trace}
        previous = [
            (np.asarray(Image.fromarray(candidate).filter(ImageFilter.MaxFilter(7))), int(candidate.sum()))
            for candidate in candidates
        ]
    return None, {"prompt_frame": None, "seed_pixels": 0, "trace": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "people", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--height-range", nargs=2, type=float, metavar=("LOW", "HIGH"),
                        default=(0.45, 0.85), help="Candidate center relative to target mask height")
    args = parser.parse_args()
    low, high = args.height_range
    if not 0 <= low < high <= 1:
        parser.error("height range must satisfy 0 <= LOW < HIGH <= 1")
    args.output.mkdir(parents=True, exist_ok=False)
    seed, report = select_seed(args.evidence, args.people, args.height_range)
    report["height_range"] = args.height_range
    if seed is not None:
        Image.fromarray(seed.astype(np.uint8) * 255).save(args.output / "seed.png")
    (args.output / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Prompt frame: {report['prompt_frame']}, seed pixels: {report['seed_pixels']}")


if __name__ == "__main__":
    main()
