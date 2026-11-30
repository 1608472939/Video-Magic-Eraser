"""Compare experimental shadow masks side by side, using the same frame pixels."""

import argparse
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--person-masks", type=Path, required=True)
    parser.add_argument("--frames-to-show", nargs="+", default=["00000", "00006", "00012", "00023"])
    args = parser.parse_args()
    methods = ["geometry", "chroma", "temporal"]
    counts = {method: [] for method in methods}
    expected = {path.stem for path in args.frames.glob("*.jpg")}
    for method in methods:
        found = {path.stem for path in (args.trials / method / "masks").glob("*.png")}
        if found != expected:
            raise ValueError(f"{method}: missing {sorted(expected - found)}, extra {sorted(found - expected)}")
    for frame in sorted(expected):
        with Image.open(args.person_masks / f"{frame}.png") as image:
            person = image.convert("L")
        for method in methods:
            with Image.open(args.trials / method / "masks" / f"{frame}.png") as image:
                mask = image.convert("L")
            histogram = mask.histogram()
            if mask.size != person.size or sum(histogram[1:255]):
                raise ValueError(f"{method}/{frame}: expected same-size binary mask")
            if ImageChops.multiply(person, mask).getbbox():
                raise ValueError(f"{method}/{frame}: overlaps target person")
            counts[method].append(histogram[255])
    for method, areas in counts.items():
        print(f"{method}: {len(areas)} masks, {sum(area > 0 for area in areas)} nonempty, "
              f"candidate pixels per frame: {min(areas)}–{max(areas)}")
    columns = ["original", *methods]
    first = args.frames / f"{args.frames_to_show[0]}.jpg"
    with Image.open(first) as image:
        width, height = image.size
    gutter, label = 12, 24
    cell_width, cell_height = width + gutter, height + label + gutter
    sheet = Image.new("RGB", (cell_width * len(columns) + gutter,
                              cell_height * len(args.frames_to_show) + gutter), "#17202a")
    draw = ImageDraw.Draw(sheet)
    for row, frame in enumerate(args.frames_to_show):
        with Image.open(args.frames / f"{frame}.jpg") as image:
            original = image.convert("RGB")
        tint = Image.blend(original, Image.new("RGB", original.size, "#00e5ff"), 0.55)
        for col, method in enumerate(columns):
            x, y = gutter + col * cell_width, gutter + row * cell_height
            draw.text((x, y), f"{frame}  {method}", fill="white")
            preview = original
            if method != "original":
                with Image.open(args.trials / method / "masks" / f"{frame}.png") as mask:
                    preview = Image.composite(tint, original, mask.convert("L"))
            sheet.paste(preview, (x, y + label))
    sheet.save(args.trials / "comparison.png")


if __name__ == "__main__":
    main()
