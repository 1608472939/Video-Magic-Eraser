"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("file-input");
const upload = byId("upload");
const sample = byId("sample");
const start = byId("start");
const frame = byId("frame");
const still = byId("still");
const marker = byId("marker");
const player = byId("player");
const compare = byId("compare");
const download = byId("download");
const reselect = byId("reselect");
const status = byId("status");
const progress = byId("progress");
const jobName = byId("job-name");
const clipMeta = byId("clip-meta");
const note = byId("preview-note");
const coord = byId("coord");
const demoHeaders = { "X-Demo-Request": "1" };
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const processing = {
  preparing: "正在解码视频并提取首帧…",
  queued: "任务已提交，正在等待 GPU…",
  tracking: "正在分割并追踪你选中的人物…",
  shadow: "正在查找并追踪目标的投影…",
  repair: "正在修复遮挡区域的背景纹理…",
  encoding: "正在编码修复视频…",
};
let job = {};
let point = null;
let uploadPercent = 0;
let generation = 0;
let view = "";
let stillReady = false;

function media(name) {
  return `/api/jobs/${job.id}/${name}`;
}

function switchView(nextView) {
  if (nextView === view) return;
  const time = view ? player.currentTime : 0;
  const resume = view && !player.paused;
  view = nextView;
  for (const button of compare.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === view));
  }
  player.onloadedmetadata = () => {
    player.currentTime = Math.min(time, player.duration);
    if (resume) player.play().catch(() => {});
  };
  player.src = media(nextView === "before" ? "before.mp4" : "result.mp4");
}

function render() {
  const active = Boolean(processing[job.phase]) || job.phase === "uploading";
  const hasFrame = Boolean(job.id && job.width);
  const done = job.phase === "done";
  byId("empty").hidden = hasFrame;
  frame.hidden = !hasFrame || done;
  frame.disabled = active || !stillReady;
  player.hidden = !done;
  compare.hidden = !done;
  if (done) {
    switchView("result");
    download.href = media("download");
  }
  upload.disabled = active;
  sample.disabled = active;
  start.hidden = done;
  start.disabled = active || !point || !stillReady;
  download.hidden = !done;
  reselect.hidden = !done;
  byId("preview-title").textContent = done ? "修复对比" : hasFrame ? "视频首帧" : "视频预览";
  clipMeta.hidden = !hasFrame || done;
  clipMeta.textContent = hasFrame ? `${job.width} × ${job.height} · ${job.seconds.toFixed(1)} 秒` : "";
  jobName.hidden = !job.name;
  jobName.textContent = job.name || "";
  note.textContent = done ? "切换视图时保留当前播放位置。"
    : hasFrame ? "可点击更新位置，选中后开始消除。" : "载入后会显示首帧，可直接点选人物。";
  marker.hidden = !point || !hasFrame;
  coord.textContent = point && !done ? `(${point.x}, ${point.y})` : "";
  if (point && hasFrame) {
    marker.style.left = `${100 * (point.x + 0.5) / job.width}%`;
    marker.style.top = `${100 * (point.y + 0.5) / job.height}%`;
  }

  progress.hidden = !active;
  if (job.phase === "uploading") progress.value = uploadPercent;
  else progress.removeAttribute("value");
  status.classList.toggle("error", job.phase === "failed");
  let message = job.error || processing[job.phase];
  if (job.phase === "uploading") message = uploadPercent < 100 ? `正在上传… ${uploadPercent}%` : "正在接收视频…";
  if (done) {
    message = job.shadow_frames
      ? `处理完成。${job.shadow_frames} 帧加入了人物以外的投影区域。`
      : "处理完成。本次没有找到符合接地条件的投影。";
  }
  if (!message) message = point ? "已选中目标，可以开始消除。" : "先打开视频，再点击首帧中的人物身体。";
  if (status.textContent !== message) status.textContent = message;
}

async function request(path, payload) {
  const options = payload === undefined ? { cache: "no-store" }
    : { method: "POST", headers: { ...demoHeaders, "Content-Type": "application/json" }, body: JSON.stringify(payload) };
  const response = await fetch(path, options);
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.error || "演示服务暂时无法响应，请刷新后重试。");
  return result;
}

function uploadFile(file, token) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.setRequestHeader("X-Demo-Request", "1");
    xhr.responseType = "json";
    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable && generation === token) {
        uploadPercent = Math.round(100 * event.loaded / event.total);
        render();
      }
    });
    xhr.addEventListener("load", () => {
      if (xhr.status === 202 && xhr.response?.id) resolve(xhr.response);
      else reject(new Error(xhr.response?.error || "上传失败，请检查文件和演示服务。"));
    });
    xhr.addEventListener("error", () => reject(new Error("连接中断，请确认本地演示服务正在运行。")));
    const form = new FormData();
    form.append("video", file);
    xhr.send(form);
  });
}

async function watch(token) {
  while (generation === token) {
    const updated = await request(`/api/jobs/${job.id}`);
    if (generation !== token) return;
    job = updated;
    if (job.width && !still.hasAttribute("src")) {
      frame.style.setProperty("--frame-width", `calc(min(53vh, 470px) * ${job.width / job.height})`);
      frame.style.setProperty("--frame-ratio", `${job.width} / ${job.height}`);
      still.src = media("first.jpg");
    }
    render();
    if (!processing[job.phase]) return;
    await sleep(850);
  }
}

function showError(error) {
  job = { ...job, phase: "failed", error: error.message || "无法连接本地演示服务。" };
  render();
}

async function load(file) {
  if (upload.disabled) return;
  if (file && !/\.(mp4|mov|webm)$/i.test(file.name)) {
    status.textContent = "请选择 MP4、MOV 或 WebM 视频。";
    status.classList.add("error");
    return;
  }
  if (file && file.size > 50 * 1024 ** 2) {
    status.textContent = "文件不能超过 50 MB。";
    status.classList.add("error");
    return;
  }
  const token = ++generation;
  player.pause();
  player.removeAttribute("src");
  player.load();
  still.removeAttribute("src");
  stillReady = false;
  view = "";
  point = null;
  job = { name: file?.name || "林荫路 · 项目样片", phase: file ? "uploading" : "preparing" };
  uploadPercent = 0;
  render();
  try {
    const { id } = await (file ? uploadFile(file, token) : request("/api/jobs/sample", {}));
    if (generation !== token) return;
    job.id = id;
    await watch(token);
  } catch (error) {
    if (generation === token) showError(error);
  }
}

function choose(x, y) {
  point = {
    x: Math.max(0, Math.min(job.width - 1, Math.floor(x))),
    y: Math.max(0, Math.min(job.height - 1, Math.floor(y))),
  };
  render();
}

still.addEventListener("load", () => { stillReady = true; render(); });
still.addEventListener("error", () => showError(new Error("首帧载入失败，请重新打开视频。")));
upload.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) load(fileInput.files[0]);
  fileInput.value = "";
});
sample.addEventListener("click", () => load());
for (const type of ["dragover", "dragleave", "drop"]) {
  upload.addEventListener(type, (event) => {
    event.preventDefault();
    upload.classList.toggle("dragging", type === "dragover" && !upload.disabled);
    if (type === "drop" && event.dataTransfer.files[0]) load(event.dataTransfer.files[0]);
  });
}
frame.addEventListener("click", (event) => {
  if (!event.detail) {
    if (!point) choose(job.width / 2, job.height / 2);
    return;
  }
  const bounds = still.getBoundingClientRect();
  choose((event.clientX - bounds.left) * job.width / bounds.width,
    (event.clientY - bounds.top) * job.height / bounds.height);
});
frame.addEventListener("keydown", (event) => {
  const direction = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[event.key];
  if (!direction) return;
  event.preventDefault();
  const step = event.shiftKey ? 10 : 1;
  choose((point?.x ?? job.width / 2) + direction[0] * step,
    (point?.y ?? job.height / 2) + direction[1] * step);
});
start.addEventListener("click", async () => {
  if (start.disabled || !point) return;
  const token = ++generation;
  job = { ...job, phase: "queued", error: null };
  render();
  try {
    await request(`/api/jobs/${job.id}/process`, point);
    await watch(token);
  } catch (error) {
    if (generation === token) showError(error);
  }
});
compare.addEventListener("click", (event) => {
  if (event.target instanceof HTMLButtonElement) switchView(event.target.dataset.view);
});
reselect.addEventListener("click", () => {
  player.pause();
  view = "";
  point = null;
  job = { ...job, phase: "ready" };
  render();
  frame.focus();
});

render();
