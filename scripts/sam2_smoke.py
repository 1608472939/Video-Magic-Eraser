"""Run one positive click on frame zero and export SAM 2.1 Tiny masks."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from sam2.build_sam import build_sam2_video_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--point", nargs=2, type=int, metavar=("X", "Y"))
    prompt.add_argument("--mask", type=Path, help="Binary first-frame mask prompt")
    parser.add_argument("--prompt-frame", type=int, default=0)
    args = parser.parse_args()

    frames = sorted(args.frames.glob("*.jpg"), key=lambda path: int(path.stem))
    if not frames:
        parser.error("the frames directory must contain numerically named JPEGs")
    if not 0 <= args.prompt_frame < len(frames):
        parser.error("prompt frame index is out of range")
    with Image.open(frames[0]) as frame:
        width, height = frame.size
    if args.point:
        x, y = args.point
        if not (0 <= x < width and 0 <= y < height):
            parser.error(f"point must lie within the {width} x {height} first frame")
    else:
        with Image.open(args.mask) as image:
            if image.size != (width, height):
                parser.error("mask must match first-frame dimensions")
            initial_mask = np.asarray(image.convert("L")) > 0
        if not initial_mask.any():
            parser.error("mask prompt must contain foreground pixels")
    args.output.mkdir(parents=True, exist_ok=False)
    masks = args.output / "masks"
    masks.mkdir()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(args.checkpoint),
            apply_postprocessing=False,
        )
        state = predictor.init_state(video_path=str(args.frames))
        if args.point:
            predictor.add_new_points_or_box(
                state, frame_idx=args.prompt_frame, obj_id=1,
                points=np.array([[x, y]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),
            )
        else:
            predictor.add_new_mask(state, frame_idx=args.prompt_frame, obj_id=1, mask=initial_mask)
        for frame in frames[:args.prompt_frame]:
            Image.new("L", (width, height)).save(masks / f"{frame.stem}.png")
        for index, _, logits in predictor.propagate_in_video(state):
            mask = (logits[0, 0] > 0).to(torch.uint8).cpu().numpy() * 255
            Image.fromarray(mask).save(masks / f"{frames[index].stem}.png")
            if index in {args.prompt_frame, len(frames) // 2, len(frames) - 1}:
                with Image.open(frames[index]) as frame:
                    overlay = Image.blend(frame.convert("RGB"), Image.new("RGB", frame.size, "lime"), 0.38)
                    Image.composite(overlay, frame.convert("RGB"), Image.fromarray(mask)).save(
                        args.output / f"preview-{frames[index].stem}.jpg"
                    )
    torch.cuda.synchronize()
    stats = {
        "point": args.point,
        "prompt_frame": args.prompt_frame,
        "mask_prompt": str(args.mask) if args.mask else None,
        "frame_size": [width, height],
        "masks": len(list(masks.glob("*.png"))),
        "elapsed_seconds_including_load_and_export": round(perf_counter() - start, 2),
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
