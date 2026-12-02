"""Start from visible feet or search for delayed cast shadows on nearby surfaces."""
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from scripts.integrate_propainter import write_png
from src.shadow_detection.delayed_trial import align, align_tiles
from src.shadow_detection.select_delayed_seed import read_mask, select_seed


def visible_contact(person, seed):
    if not seed.any():
        return False
    _, top, _, height = cv.boundingRect(person.astype(np.uint8))
    # At a truncated foot the seed can lie on a static pavement edge.
    return top + height < person.shape[0] - 1


def write_evidence(paths, people, work, size):
    history = []
    kernel = np.ones((3, 3), np.uint8)
    rows, cols = np.ogrid[:size[1], :size[0]]
    for path, original_mask in zip(paths, people):
        name = path.with_suffix(".png").name
        with Image.open(path) as source:
            image = source.convert("RGB")
            if image.size != size:
                image = image.resize(size, Image.Resampling.LANCZOS)
            image.save(work / "frames" / path.name, quality=97)
            gray = np.asarray(image.convert("L"), dtype=np.float32)
        person = cv.resize(original_mask, size, interpolation=cv.INTER_NEAREST)
        write_png(work / "people" / name, person)
        blocked = cv.dilate(person, kernel) > 0
        x, y, width, height = cv.boundingRect(person)
        zone = (~blocked & (cols >= x - 0.8 * height) & (cols <= x + width - 1 + 0.8 * height)
                & (rows <= y + height - 1 + 0.15 * height))
        # Early references reveal persistent darkening. Recent references can
        # confirm new projections even if the camera or illumination has moved.
        references = [
            ("early", history[:4], align_tiles, False, 0.35, "thin"),
            ("high", history[-4:], align_tiles, True, 0.10, "high-thin"),
            ("recent", history[-4:], align, False, 0.35, None),
        ]
        for label, refs, align_background, fine, top, thin in references:
            votes = np.zeros_like(person)
            for ref in refs:
                background, invalid = align_background(ref, gray, blocked, fine)
                votes += ~invalid & (background - gray > 9) & (gray < 0.92 * background)
            required = max(1, min(2, len(refs)))
            detected = zone & (rows >= y + top * height) & (votes >= required)
            raw = detected.astype(np.uint8) * 255
            if thin:
                write_png(work / thin / name, raw)
            write_png(work / label / name, cv.morphologyEx(raw, cv.MORPH_OPEN, kernel))
        history.append((gray, blocked))


def delayed_shadows(paths, people, work, checkpoint, run):
    """Run the three research height bands at their calibrated spatial resolution."""
    scripts = Path(__file__).resolve().parent
    height, width = people[0].shape
    scale = min(1.0, 320 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if min(size) < 24 or len(paths) < 3:
        return [np.zeros_like(mask) for mask in people]
    for name in ("frames", "people", "early", "thin", "recent", "high", "high-thin"):
        (work / name).mkdir(parents=True)
    write_evidence(paths, people, work, size)

    names = [path.with_suffix(".png").name for path in paths]
    outputs = []
    for label, low, high in [("platform", 0.45, 0.85), ("far", 0.30, 0.45), ("wall", 0.10, 0.35)]:
        evidence = work / ("high" if label == "wall" else "early")
        seed, info = select_seed(evidence, work / "people", (low, high))
        if seed is None:
            continue
        branch = work / label
        branch.mkdir()
        write_png(branch / "seed.png", seed.astype(np.uint8) * 255)
        start = str(info["prompt_frame"])
        run([sys.executable, "-m", "scripts.sam2_smoke", work / "frames", checkpoint, branch / "sam",
             "--mask", branch / "seed.png", "--prompt-frame", start], timeout=240)
        if label == "wall":
            options = ["--backfill-evidence", work / "high-thin", "--backfill-frames", "1"]
        elif label == "platform":
            # The dedicated episode recovery below owns the first later return.
            options = ["--backfill-evidence", work / "thin"]
        else:
            options = ["--person-masks", work / "people", "--support-masks", work / "recent",
                       "--one-frame-bridge", "--backfill-evidence", work / "thin"]
        run([sys.executable, scripts / "gated_platform_trial.py", work / "frames", branch / "sam/masks",
             evidence, branch / "tracked", "--start", start, *options], timeout=240)
        final = branch / "tracked/masks"
        if label == "platform" and any(read_mask(final / name).any() for name in names):
            run([sys.executable, scripts / "recover_shadow_episode.py", work / "early", work / "high",
                 work / "people", final, branch / "again", "--follow-radius", "12", "--split-confidence"],
                timeout=240)
            run([sys.executable, scripts / "expand_platform_coverage.py", work / "frames", work / "people",
                 work / "early", branch / "again/masks", branch / "again/uncertain", branch / "refined",
                 "--recover-thin", "--close-gaps", "--retain-upper"], timeout=360)
            final = branch / "refined/masks"
        outputs.append(final)

    tracks = []
    for name in names:
        merged = np.zeros((size[1], size[0]), np.uint8)
        for folder in outputs:
            with Image.open(folder / name) as mask:
                merged |= np.asarray(mask.convert("L"))
        tracks.append(cv.resize(merged, (width, height), interpolation=cv.INTER_NEAREST))
    return tracks
