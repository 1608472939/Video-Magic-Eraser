"""Encode an original-versus-mask preview without saving intermediate frames."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageColor, ImageDraw


def preview_frame(frame, mask_layers, stem):
    width, height = frame.size
    header = 24
    overlay = frame
    for label, folder, color in mask_layers:
        with Image.open(folder / f"{stem}.png") as source:
            if source.size != frame.size:
                raise ValueError(f"{label}: mask size differs at frame {stem}")
            mask = source.convert("L")
        tint = Image.blend(overlay, Image.new("RGB", frame.size, color), 0.55)
        overlay = Image.composite(tint, overlay, mask)

    panel = Image.new("RGB", (2 * width, height + header), "#19222d")
    panel.paste(frame, (0, header))
    panel.paste(overlay, (width, header))
    draw = ImageDraw.Draw(panel)
    draw.text((5, 5), f"Original  {stem}", fill="white")
    x = width + 5
    for label, _, color in mask_layers:
        draw.text((x, 5), label, fill=color)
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
    with Image.open(frames[0]) as first:
        size = first.size
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        temporary = Path(staging) / "preview.mp4"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{size[0] * 2}x{size[1] + 24}", "-framerate", str(args.fps),
            "-i", "-", "-an", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(temporary),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for path in frames:
                with Image.open(path) as image:
                    if image.size != size:
                        raise ValueError(f"inconsistent frame size at {path.name}")
                    panel = preview_frame(image.convert("RGB"), layers, path.stem)
                encoder.stdin.write(panel.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise subprocess.CalledProcessError(encoder.returncode, command)
        temporary.rename(args.output)
    print(f"Encoded {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
