"""Compare unconstrained propagation with frame-local darkening evidence."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def nearby(mask, radius):
    return np.asarray(Image.fromarray(mask).filter(ImageFilter.MaxFilter(radius * 2 + 1)))


def center(mask):
    y, x = np.nonzero(mask)
    return np.array([np.median(y), np.median(x)]) if y.size else None


def reacquire(evidence, anchor, movement, pending):
    y, x = np.ogrid[:evidence.shape[0], :evidence.shape[1]]
    target_y, target_x = center(anchor) + movement
    window = ((y - target_y) / 10)**2 + ((x - target_x) / 14)**2 <= 1
    candidate = evidence & window
    if pending is None:
        return np.zeros_like(candidate), candidate
    stable = candidate & nearby(pending, 2)
    return (stable if stable.sum() >= 12 else np.zeros_like(stable)), candidate


def backfill(frames, start, anchor, evidence, weak_evidence, limit):
    """Recover up to two earlier frames after the seed has been confirmed."""
    recovered = {}
    for index in range(start - 1, max(-1, start - limit - 1), -1):
        name = f"{frames[index].stem}.png"
        vicinity = nearby(anchor, 3)
        strong = read_mask(evidence / name) & vicinity
        if strong.sum() >= 5:
            recovered[index] = strong
            anchor = strong
            continue
        weak = read_mask(weak_evidence / name) & vicinity
        if weak.sum() >= 5:
            recovered[index] = weak
        break
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "track", "evidence", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--person-masks", type=Path,
                        help="Enable bounded reacquisition using target motion")
    parser.add_argument("--support-masks", type=Path,
                        help="Require recent-reference evidence when restarting a track")
    parser.add_argument("--one-frame-bridge", action="store_true",
                        help="On the first evidence gap, retain only overlap with the last trusted mask")
    parser.add_argument("--backfill-evidence", type=Path,
                        help="Offline only: restore up to two frames before the confirmed seed")
    parser.add_argument("--backfill-frames", type=int, choices=(1, 2), default=2,
                        help="Limit restoration to the specified number of earlier frames")
    parser.add_argument("--weak-tail-evidence", type=Path,
                        help="After SAM goes empty, retain corroborated anchor pixels for up to two frames")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    masks = args.output / "masks"
    masks.mkdir(exist_ok=True)
    frames = sorted(args.frames.glob("*.jpg"))
    if not 0 <= args.start < len(frames):
        parser.error("start frame index is out of range")
    indices = {args.start - 2, args.start - 1, args.start, args.start + 4, 16, 17, 18, 19, 23, 32, len(frames) - 1}
    earlier_masks = {}
    if args.backfill_evidence:
        name = f"{frames[args.start].stem}.png"
        confirmed = read_mask(args.track / name) & read_mask(args.evidence / name)
        if confirmed.any():
            earlier_masks = backfill(frames, args.start, confirmed, args.evidence,
                                     args.backfill_evidence, args.backfill_frames)
    previews, stats = [], []
    anchor = None
    missed = 0
    anchor_person = None
    pending = None
    restarted = False
    for i, path in enumerate(frames):
        name = f"{path.stem}.png"
        raw = read_mask(args.track / name)
        evidence = read_mask(args.evidence / name)
        supported = evidence
        if args.support_masks:
            supported = evidence & nearby(read_mask(args.support_masks / name), 2)
        person = center(read_mask(args.person_masks / name)) if args.person_masks else None
        result = np.zeros_like(raw)
        recovered = False
        bridged = False
        weak_tail = False
        if i in earlier_masks:
            result = earlier_masks[i]
        elif i == args.start:
            result = raw & evidence
            anchor = result if result.any() else None
            anchor_person = person
        elif anchor is not None:
            # Allow a candidate to move onto a neighboring surface, with a smaller
            # search around the last supported location than around raw SAM output.
            if missed == 0 or not args.person_masks:
                current = supported if restarted else evidence
                result = current & nearby(anchor, 5) & (raw | nearby(anchor, 3))
            if not result.any() and person is not None and anchor_person is not None:
                result, pending = reacquire(supported, anchor, person - anchor_person, pending)
                recovered = bool(result.any())
                restarted = restarted or recovered
            else:
                pending = None
            if result.any():
                anchor = result
                anchor_person = person
                missed = 0
                pending = None
            else:
                if args.one_frame_bridge and missed == 0:
                    result = raw & anchor
                    bridged = bool(result.any())
                if args.weak_tail_evidence and missed < 2 and not raw.any():
                    confirmed = anchor & read_mask(args.weak_tail_evidence / name)
                    if confirmed.sum() >= 5:
                        result = confirmed
                        weak_tail = True
                missed += 1
                if missed >= (6 if args.person_masks else 3):
                    anchor = None
        Image.fromarray(result.astype(np.uint8) * 255).save(masks / name)
        stats.append((i, int(raw.sum()), int(evidence.sum()), int(result.sum()), recovered, bridged,
                      i in earlier_masks, weak_tail))
        if i in indices:
            with Image.open(path) as image:
                frame = image.convert("RGB")
            previews.append((i, frame, raw, result))

    width, height = previews[0][1].size
    sheet = Image.new("RGB", (len(previews) * width, 2 * (height + 22)), "#18212b")
    draw = ImageDraw.Draw(sheet)
    for col, (index, frame, raw, result) in enumerate(previews):
        tint = Image.blend(frame, Image.new("RGB", frame.size, "lime"), 0.55)
        for row, (name, mask) in enumerate((("SAM", raw), ("gated", result))):
            x, y = col * width, row * (height + 22)
            draw.text((x + 4, y + 3), f"{index:05d} {name}  {mask.sum()} px", fill="white")
            sheet.paste(Image.composite(tint, frame, Image.fromarray(mask)), (x, y + 22))
    sheet.save(args.output / "comparison.png")
    with (args.output / "stats.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "sam_pixels", "evidence_pixels", "retained_pixels",
                         "reacquired", "bridged", "backfilled", "weak_tail"))
        writer.writerows(stats)


if __name__ == "__main__":
    main()
