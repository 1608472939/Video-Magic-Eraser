"""Ablate protected-object masks and a conservative cropped-target check."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("people", type=Path)
    parser.add_argument("trials", type=Path)
    args = parser.parse_args()
    output = args.trials / "protected"
    stages = ["geometry", "protected", "protected+crop-check"]
    for stage in stages[1:]:
        (output / stage).mkdir(parents=True, exist_ok=True)
    rows = []
    previews = []
    recent_heights = []
    for path in sorted(args.frames.glob("*.jpg")):
        name = f"{path.stem}.png"
        person = read_mask(args.people / name)
        base = read_mask(args.trials / "geometry" / "masks" / name)
        protected = np.zeros_like(person)
        for object_name in ("rider", "cart"):
            protected |= read_mask(args.trials / f"protect-{object_name}" / "masks" / name)
        protected = np.asarray(Image.fromarray(protected).filter(ImageFilter.MaxFilter(3)))
        y, x = np.nonzero(person)
        height = int(np.ptp(y)) + 1 if y.size else 0
        reference_height = max(recent_heights[-8:], default=height)
        cropped = not height or (int(x.min()) <= 1 and height < 0.75 * reference_height)
        if not cropped:
            recent_heights.append(height)
        filtered = base & ~protected
        gated = np.zeros_like(filtered) if cropped else filtered
        for stage, mask in zip(stages[1:], (filtered, gated)):
            Image.fromarray(mask.astype(np.uint8) * 255).save(output / stage / name)
        rows.append({"frame": path.stem, "target_height": height, "reference_height": reference_height,
                     "cropped": bool(cropped),
                     **{stage: int(mask.sum()) for stage, mask in zip(stages, (base, filtered, gated))}})
        if path.stem in {"00000", "00006", "00012", "00023"}:
            with Image.open(path) as image:
                frame = image.convert("RGB")
            previews.append((path.stem, frame, [base, filtered, gated]))
    width, height = previews[0][1].size
    sheet = Image.new("RGB", (3 * (width + 10), len(previews) * (height + 25)), "#17202a")
    draw = ImageDraw.Draw(sheet)
    for row, (stem, frame, masks) in enumerate(previews):
        tint = Image.blend(frame, Image.new("RGB", frame.size, "#00e5ff"), 0.6)
        for col, (stage, mask) in enumerate(zip(stages, masks)):
            x, y = col * (width + 10), row * (height + 25)
            draw.text((x, y + 4), f"{stem} {stage}", fill="white")
            sheet.paste(Image.composite(tint, frame, Image.fromarray(mask)), (x, y + 22))
    sheet.save(output / "comparison.png")
    (output / "stats.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
