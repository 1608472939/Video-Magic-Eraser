"""Local demo HTTP server. Run with the project's CUDA Python environment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from uuid import uuid4
from zipfile import ZipFile
import shutil

from flask import Flask, jsonify, request, send_file

from .pipeline import DemoError, FIXTURE, SAMPLE_NAME, erase, make_sample, prepare_video


UI = Path(__file__).resolve().parent
MAX_BYTES = 50 * 1024**2
MAX_JOBS = 8
JOB_TTL = 60 * 60
BUSY = {"receiving", "preparing", "queued", "tracking", "shadow", "repair", "encoding"}


@dataclass
class Job:
    id: str
    directory: Path
    name: str
    phase: str = "receiving"
    info: dict = field(default_factory=dict)
    point: tuple | None = None
    error: str | None = None
    shadow_frames: int | None = None
    touched: float = field(default_factory=monotonic)

    def status(self):
        return {
            "id": self.id, "name": self.name, "phase": self.phase, "error": self.error,
            "point": self.point, "shadow_frames": self.shadow_frames, **self.info,
        }


def create_app(storage, workers):
    app = Flask(__name__, static_folder=str(UI / "static"), static_url_path="/static")
    app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES + 1024**2,
                      TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    jobs = {}
    lock = Lock()

    def update(job, phase, **fields):
        with lock:
            job.phase = phase
            job.touched = monotonic()
            for name, value in fields.items():
                setattr(job, name, value)

    def add_job(name):
        with lock:
            now = monotonic()
            expired = [key for key, value in jobs.items()
                       if value.phase not in BUSY and now - value.touched > JOB_TTL]
            for key in expired:
                shutil.rmtree(jobs.pop(key).directory)
            if len(jobs) >= MAX_JOBS:
                finished = sorted((value for value in jobs.values() if value.phase not in BUSY),
                                  key=lambda value: value.touched)
                if not finished:
                    return None
                oldest = finished[0]
                shutil.rmtree(oldest.directory)
                del jobs[oldest.id]
            identity = uuid4().hex
            directory = storage / identity
            directory.mkdir()
            job = Job(identity, directory, name)
            jobs[identity] = job
            return job

    def prepare(job, sample=False):
        try:
            if sample:
                make_sample(job.directory)
            update(job, "ready", info=prepare_video(job.directory))
        except DemoError as exc:
            update(job, "failed", error=str(exc))
        except Exception:
            app.logger.exception("Could not prepare job %s", job.id)
            update(job, "failed", error="视频准备失败，请检查服务的 FFmpeg 环境。")

    def process(job):
        try:
            count = erase(job.directory, job.point, lambda phase: update(job, phase))
            update(job, "done", shadow_frames=count)
        except DemoError as exc:
            update(job, "failed", error=str(exc))
        except Exception:
            app.logger.exception("Could not complete job %s", job.id)
            update(job, "failed", error="处理失败，请查看服务终端中的模型日志；可以在此重新选点。")

    def problem(message, status):
        return jsonify(error=message), status

    @app.before_request
    def require_local_action():
        # A cross-site browser form cannot set this header, and the demo sends no CORS headers.
        if request.method == "POST" and request.headers.get("X-Demo-Request") != "1":
            return problem("请从本地演示页发起请求。", 403)

    @app.errorhandler(413)
    def upload_too_large(_error):
        return problem("文件不能超过 50 MB。", 413)

    @app.after_request
    def response_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.path.startswith("/api/jobs"):
            response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.get("/")
    def index():
        return send_file(UI / "static/index.html")

    @app.get("/api/sample/cover")
    def cover():
        if not FIXTURE.is_file():
            return problem("项目样片不可用。", 404)
        with ZipFile(FIXTURE) as archive:
            return send_file(BytesIO(archive.read("frames/00000.jpg")), mimetype="image/jpeg")

    @app.post("/api/jobs")
    def upload():
        file = request.files.get("video")
        if not file or Path(file.filename).suffix.lower() not in {".mp4", ".mov", ".webm"}:
            return problem("请选择 MP4、MOV 或 WebM 视频。", 400)
        job = add_job(file.filename[:180])
        if not job:
            return problem("当前任务较多，请稍后再试。", 429)
        try:
            file.save(job.directory / "source")
            if (job.directory / "source").stat().st_size > MAX_BYTES:
                update(job, "failed")
                (job.directory / "source").unlink()
                return problem("文件不能超过 50 MB。", 413)
        except OSError:
            app.logger.exception("Could not save upload")
            update(job, "failed")
            return problem("无法保存视频，请检查演示服务的磁盘。", 500)
        update(job, "preparing")
        workers.submit(prepare, job)
        return jsonify(id=job.id), 202

    @app.post("/api/jobs/sample")
    def sample():
        if not FIXTURE.is_file():
            return problem("项目样片不可用。", 404)
        job = add_job(SAMPLE_NAME)
        if not job:
            return problem("当前任务较多，请稍后再试。", 429)
        update(job, "preparing")
        workers.submit(prepare, job, True)
        return jsonify(id=job.id), 202

    @app.get("/api/jobs/<identity>")
    def status(identity):
        with lock:
            job = jobs.get(identity)
            if not job:
                return problem("任务已过期，请重新打开视频。", 404)
            job.touched = monotonic()
            return jsonify(job.status())

    @app.post("/api/jobs/<identity>/process")
    def start(identity):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return problem("请提供有效的首帧坐标。", 400)
        x, y = payload.get("x"), payload.get("y")
        with lock:
            job = jobs.get(identity)
            if not job:
                return problem("任务已过期，请重新打开视频。", 404)
            if job.phase not in {"ready", "failed", "done"} or not job.info:
                return problem("当前任务还不能开始处理。", 409)
            if not (type(x) is int and type(y) is int and
                    0 <= x < job.info["width"] and 0 <= y < job.info["height"]):
                return problem("点击位置超出了画面范围。", 400)
            job.phase, job.point, job.error, job.shadow_frames = "queued", (x, y), None, None
            job.touched = monotonic()
        workers.submit(process, job)
        return jsonify(id=job.id), 202

    @app.get("/api/jobs/<identity>/<media>")
    def job_media(identity, media):
        with lock:
            job = jobs.get(identity)
            if not job:
                return problem("任务已过期，请重新打开视频。", 404)
            if media == "first.jpg" and job.info:
                path, mime = job.directory / "frames/00000.jpg", "image/jpeg"
            elif media in {"before.mp4", "result.mp4", "download"} and job.phase == "done":
                path = job.directory / ("result.mp4" if media == "download" else media)
                mime = "video/mp4"
            else:
                return problem("文件尚未就绪。", 404)
            job.touched = monotonic()
            return send_file(path, mimetype=mime, conditional=True, as_attachment=media == "download",
                             download_name="video-magic-eraser.mp4" if media == "download" else None)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="video-magic-eraser-") as storage, ThreadPoolExecutor(max_workers=1) as workers:
        create_app(Path(storage), workers).run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
