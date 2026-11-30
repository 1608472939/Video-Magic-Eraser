"""Encode an original-versus-mask preview without saving intermediate frames."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageColor, ImageDraw, ImageFont


HEADER_HEIGHT = 46


def preview_frame(frame, mask_layers, stem, seconds, frame_font):
    width, height = frame.size
    overlay = frame
    for label, folder, color in mask_layers:
        with Image.open(folder / f"{stem}.png") as source:
            if source.size != frame.size:
                raise ValueError(f"{label}: mask size differs at frame {stem}")
            mask = source.convert("L")
        tint = Image.blend(overlay, Image.new("RGB", frame.size, color), 0.55)
        overlay = Image.composite(tint, overlay, mask)

    panel = Image.new("RGB", (2 * width, height + HEADER_HEIGHT), "#19222d")
    panel.paste(frame, (0, HEADER_HEIGHT))
    panel.paste(overlay, (width, HEADER_HEIGHT))
    draw = ImageDraw.Draw(panel)
    for offset in (0, width):
        draw.text((offset + 6, 3), f"FRAME {stem}", font=frame_font, fill="white")
    draw.text((6, 30), f"Original  {seconds:.2f} s", fill="white")
    x = width + 5
    for label, _, color in mask_layers:
        draw.text((x, 30), label, fill=color)
        x += round(draw.textlength(label)) + 12
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=12)
    parser.add_argument("--layer", action="append", nargs=3, required=True,
                        metavar=("LABEL", "MASK_DIR", "COLOR"))
    args = parser.parse_args()
    if args.fps <= 0 or args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("use a positive frame rate and a new MP4 path")
    frames = sorted(path for path in args.frames.glob("*.jpg") if path.stem.isdecimal())
    if not frames:
        parser.error("no numbered JPEG frames found")
    layers = [(label, Path(folder), ImageColor.getcolor(color, "RGB"))
              for label, folder, color in args.layer]
    frame_font = ImageFont.load_default(size=20)
    with Image.open(frames[0]) as first:
        size = first.size
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        temporary = Path(staging) / "preview.mp4"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{size[0] * 2}x{size[1] + HEADER_HEIGHT}", "-framerate", str(args.fps),
            "-i", "-", "-an", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(temporary),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index, path in enumerate(frames):
                with Image.open(path) as image:
                    if image.size != size:
                        raise ValueError(f"inconsistent frame size at {path.name}")
                    panel = preview_frame(image.convert("RGB"), layers, path.stem,
                                          index / args.fps, frame_font)
                encoder.stdin.write(panel.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise subprocess.CalledProcessError(encoder.returncode, command)
        temporary.rename(args.output)
    print(f"Encoded {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
