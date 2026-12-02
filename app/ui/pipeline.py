"""Adapt the research scripts to one uploaded clip and one first-frame click."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/left-shadow-integration.zip"
CHECKPOINT = ROOT / "weights/sam2.1_hiera_tiny.pt"
PROPAINTER = ROOT / "third_party/ProPainter"
FPS = 12
MAX_SECONDS = 12
MAX_EDGE = 480
SAMPLE_NAME = "林荫路 · 项目样片"
INPUT_OPTIONS = [
    "-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm",
]


class DemoError(Exception):
    """A message that the browser can display to the visitor."""


def run(command, *, cwd=ROOT, timeout=45):
    result = subprocess.run(
        [str(arg) for arg in command], cwd=cwd, timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        check=False,
    )
    if result.returncode:
        detail = "\n".join(result.stdout.splitlines()[-16:])
        raise RuntimeError(f"{Path(command[0]).name} exited with {result.returncode}\n{detail}")
    return result.stdout


def ffmpeg(*args, timeout=45):
    return run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", *args], timeout=timeout)


def make_sample(directory):
    # Copy only numbered JPEGs. The site's sample follows the same click-to-mask path as uploads.
    with TemporaryDirectory(dir=directory) as tmp, ZipFile(FIXTURE) as archive:
        frames = Path(tmp)
        for member in archive.namelist():
            path = Path(member)
            if path.parent == Path("frames") and path.suffix == ".jpg" and path.stem.isdecimal():
                (frames / path.name).write_bytes(archive.read(member))
        ffmpeg("-framerate", FPS, "-i", frames / "%05d.jpg", "-c:v", "libx264", "-crf", 15,
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", directory / "source")


def prepare_video(directory):
    from PIL import Image

    source = directory / "source"
    try:
        media = json.loads(run([
            "ffprobe", "-v", "error", *INPUT_OPTIONS, "-select_streams", "v:0",
            "-show_entries", "format=duration:stream=width,height,duration",
            "-of", "json", source,
        ], timeout=20))
        stream = media["streams"][0]
    except (RuntimeError, subprocess.TimeoutExpired, KeyError, IndexError, json.JSONDecodeError) as exc:
        raise DemoError("无法读取视频，请选择有效的 MP4、MOV 或 WebM 文件。") from exc
    try:
        duration = float(media.get("format", {}).get("duration") or stream["duration"])
    except (KeyError, ValueError, TypeError) as exc:
        raise DemoError("无法读取视频时长，请先将视频导出为 MP4。") from exc
    if not 0.25 <= duration <= MAX_SECONDS + 0.05:
        raise DemoError(f"视频时长需在 0.25 至 {MAX_SECONDS} 秒之间。")
    if not all(2 <= stream.get(key, 0) <= 4096 for key in ("width", "height")):
        raise DemoError("视频宽高需在 2 至 4096 像素之间。")

    frames = directory / "frames"
    frames.mkdir()
    scaling = (
        f"fps={FPS},scale='min({MAX_EDGE},iw)':'min({MAX_EDGE},ih)'"
        ":force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
    )
    try:
        ffmpeg(*INPUT_OPTIONS, "-i", source, "-map", "0:v:0", "-an", "-filter_threads", 2,
               "-vf", scaling, "-threads", 2, "-frames:v", MAX_SECONDS * FPS,
               "-q:v", 2, "-start_number", 0, frames / "%05d.jpg")
        with Image.open(frames / "00000.jpg") as first:
            width, height = first.size
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
        raise DemoError("视频帧解码失败，请将视频转为常见的 H.264 MP4 后重试。") from exc
    count = len(list(frames.glob("*.jpg")))
    return {"width": width, "height": height, "frames": count, "seconds": count / FPS}


def encode_with_audio(video_input, source, output, count):
    ffmpeg(*video_input, *INPUT_OPTIONS, "-i", source, "-map", "0:v:0", "-map", "1:a:0?",
           "-c:v", "libx264", "-threads", 2, "-preset", "fast", "-crf", 18, "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-t", f"{count / FPS:.6f}", "-movflags", "+faststart", output)


def erase(directory, point, report):
    import numpy as np
    from PIL import Image

    from scripts.integrate_propainter import expand_mask, export_video, prepare
    from src.shadow_detection.contact_seed import contact_seed
    from src.shadow_detection.extend_contact_seed import extend_seed

    needed = (CHECKPOINT, PROPAINTER / "inference_propainter.py",
              *(PROPAINTER / "weights" / name for name in
                ("ProPainter.pth", "raft-things.pth", "recurrent_flow_completion.pth")))
    if not all(path.is_file() for path in needed):
        raise DemoError("演示环境缺少 SAM 2.1 或 ProPainter 权重，请检查项目配置。")

    frames = sorted((directory / "frames").glob("*.jpg"))
    source = directory / "source"
    with TemporaryDirectory(prefix="run-", dir=directory) as tmp:
        work = Path(tmp)
        sam = [sys.executable, "-m", "scripts.sam2_smoke", directory / "frames", CHECKPOINT]
        report("tracking")
        run([*sam, work / "person", "--point", *point], timeout=240)
        with Image.open(work / "person/masks/00000.png") as mask:
            target = np.asarray(mask.convert("L")) > 0
        if not target.any():
            raise DemoError("没有分割到目标，请重新点击首帧中的人物身体。")

        report("shadow")
        with Image.open(frames[0]) as image:
            seed = contact_seed(image, target)
            if seed.any():
                seed = extend_seed(image, target, seed, dominant_side=True)
        has_seed = bool(seed.any())
        if has_seed:
            seed_file = work / "seed.png"
            Image.fromarray(seed.astype(np.uint8) * 255).save(seed_file)
            run([*sam, work / "shadow", "--mask", seed_file], timeout=240)

        masks = work / "masks"
        joint = masks / "joint"
        joint.mkdir(parents=True)
        shadow_frames = 0
        for frame in frames:
            name = frame.with_suffix(".png").name
            person = work / "person/masks" / name
            with Image.open(person) as person_mask:
                foreground = np.asarray(person_mask.convert("L")) > 0
            # Include mixed foreground/background pixels around the silhouette.
            # Reuse this exact mask for inference and final compositing.
            radius = max(1, round(max(foreground.shape) * 3 / 320))
            repair_mask = expand_mask(foreground.astype(np.uint8) * 255, radius)
            if has_seed:
                with Image.open(work / "shadow/masks" / name) as shadow:
                    shade = np.asarray(shadow.convert("L")) > 0
                shadow_frames += int((shade & ~foreground).any())
                repair_mask[shade] = 255
            Image.fromarray(repair_mask).save(joint / name)

        report("repair")
        inputs = work / "inputs"
        prepare(frames, masks, inputs, variants=("joint",))
        run([
            sys.executable, ROOT / "scripts/benchmark_propainter.py",
            "--video", inputs / "frames", "--mask", inputs / "joint", "--output", work / "repaired",
            "--save_fps", FPS, "--fp16", "--subvideo_length", "24", "--mask_dilation", "0", "--save_frames",
        ], cwd=PROPAINTER, timeout=480)

        report("encoding")
        intermediate = work / "intermediate.mp4"
        export_video(frames, joint, work / "repaired/frames/frames", intermediate, FPS)
        encode_with_audio(["-framerate", FPS, "-i", frames[0].parent / "%05d.jpg"],
                          source, work / "before.mp4", len(frames))
        encode_with_audio(["-i", intermediate], source, work / "result.mp4", len(frames))
        for name in ("before.mp4", "result.mp4"):
            (work / name).replace(directory / name)
    return shadow_frames
