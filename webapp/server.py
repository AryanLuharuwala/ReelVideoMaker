"""
OmniWeaving web server. Runs on the rtxserver.
Frontend (HTML/JS) is embedded; everything else is REST.
"""
import asyncio
import json
import os
import re
import shlex
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

ROOT = Path(os.environ.get("OMNI_ROOT", "/var/tmp/nishkal/aryan/OmniWeaving"))
OUTPUTS = ROOT / "outputs"
STATE_DIR = ROOT / "server_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
JOBS_FILE = STATE_DIR / "jobs.json"

app = FastAPI()
jobs: dict[str, dict] = {}
queue: asyncio.Queue | None = None
worker_task: asyncio.Task | None = None


def load_jobs() -> None:
    global jobs
    jobs = json.loads(JOBS_FILE.read_text()) if JOBS_FILE.exists() else {}


def save_jobs() -> None:
    JOBS_FILE.write_text(json.dumps(jobs, indent=2))


MAX_FRAMES_OMNI = 121     # OmniWeaving native cap (with our manual block-wise offload)
MAX_FRAMES_LTX = 257      # LTX-Video cap

def round_frames(seconds: float, fps: int = 16, max_frames: int = MAX_FRAMES_OMNI) -> int:
    f = round(seconds * fps)
    # OmniWeaving wants 4n+1, LTX wants 8n+1 — 8n+1 satisfies both
    f = ((f - 1) // 8) * 8 + 1
    return max(9, min(max_frames, f))


@app.on_event("startup")
async def on_startup() -> None:
    global queue, worker_task
    load_jobs()
    queue = asyncio.Queue()
    # Anything that was queued or running mid-restart gets re-queued
    for jid, j in jobs.items():
        if j.get("status") in ("queued", "running"):
            j["status"] = "queued"
            j["progress"] = ""
            await queue.put(jid)
    save_jobs()
    worker_task = asyncio.create_task(worker())


async def worker() -> None:
    """Single-GPU serial worker."""
    while True:
        jid = await queue.get()
        j = jobs.get(jid)
        if not j:
            continue
        j["status"] = "running"
        j["started_at"] = datetime.now().isoformat()
        j["progress"] = "starting…"
        save_jobs()
        try:
            await run_job(jid, j)
            if j.get("output") and (OUTPUTS / j["output"]).exists():
                j["status"] = "done"
            else:
                j["status"] = "failed"
                j["error"] = j.get("error") or "no output file produced"
        except Exception as e:
            j["status"] = "failed"
            j["error"] = str(e)
        j["finished_at"] = datetime.now().isoformat()
        save_jobs()


# Match the actual 50-step diffusion progress only (has 'it/s' timing).
# Ignores small loader bars (e.g. "Loading checkpoint shards: 4/4").
PROGRESS_RE = re.compile(r"(\d+)/(\d+)\s*\[[^]]*(?:it/s|s/it)")


async def run_job(jid: str, j: dict) -> None:
    model = j.get("model", "omni")

    if model == "flux":
        out_name = f"job_{jid}.png"
        j["output"] = out_name
        save_jobs()
        cmd = (
            "source ~/anaconda3/etc/profile.d/conda.sh && conda activate omni && "
            f"cd {shlex.quote(str(ROOT))} && "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128 "
            f"python -m flux_runner "
            f"--prompt {shlex.quote(j['prompt'])} "
            f"--width {int(j.get('width', 1024))} "
            f"--height {int(j.get('height', 1024))} "
            f"--steps {int(j.get('steps', 28))} "
            f"--seed {int(j['seed'])} "
            f"--output ./outputs/{out_name}"
        )
        log_path = STATE_DIR / f"{jid}.log"
        j["log_file"] = str(log_path)
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        with open(log_path, "wb") as logf:
            while True:
                chunk = await proc.stdout.read(4096)
                if not chunk: break
                logf.write(chunk); logf.flush()
                for line in chunk.decode(errors="ignore").replace("\r", "\n").splitlines():
                    line = line.strip()
                    if not line: continue
                    m = PROGRESS_RE.search(line)
                    if m:
                        j["progress"] = f"{m.group(1)}/{m.group(2)} steps"
                        save_jobs()
                    elif "saved" in line:
                        j["progress"] = "saving…"
                        save_jobs()
        rc = await proc.wait()
        if rc != 0:
            j["error"] = f"exit code {rc} (see {log_path})"
        return

    # video path
    if model == "ltx":
        frames = round_frames(j["seconds"], fps=24, max_frames=MAX_FRAMES_LTX)
    else:
        frames = round_frames(j["seconds"], fps=16, max_frames=MAX_FRAMES_OMNI)
    j["frames"] = frames
    out_name = f"job_{jid}.mp4"
    j["output"] = out_name
    save_jobs()

    if model == "ltx":
        chain = max(1, int(j.get("chain") or 1))
        cmd = (
            "source ~/anaconda3/etc/profile.d/conda.sh && conda activate omni && "
            f"cd {shlex.quote(str(ROOT))} && "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128 "
            f"python -m ltx_runner "
            f"--prompt {shlex.quote(j['prompt'])} "
            f"--aspect {shlex.quote(j['aspect'])} "
            f"--seed {int(j['seed'])} "
            f"--frames {frames} "
            f"--chain {chain} "
            f"--output ./outputs/{out_name}"
        )
    else:
        cmd = (
            "source ~/anaconda3/etc/profile.d/conda.sh && conda activate omni && "
            f"cd {shlex.quote(str(ROOT))} && "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128 "
            f"torchrun --nproc_per_node=1 generate.py "
            f"--task t2v "
            f"--prompt {shlex.quote(j['prompt'])} "
            f"--negative_prompt {shlex.quote(j.get('negative') or 'overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, bad eyes, bad limbs, distortion')} "
            f"--aspect_ratio {shlex.quote(j['aspect'])} "
            f"--seed {int(j['seed'])} "
            f"--video_length {frames} "
            "--sparse_attn false --use_sageattn false "
            "--enable_cache false --cache_type deepcache "
            "--offloading true --group_offloading true --overlap_group_offloading false "
            f"--output_path ./outputs/{out_name} "
            "--model_path ./ckpts"
        )

    log_path = STATE_DIR / f"{jid}.log"
    j["log_file"] = str(log_path)
    proc = await asyncio.create_subprocess_exec(
        "bash", "-c", cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    with open(log_path, "wb") as logf:
        while True:
            chunk = await proc.stdout.read(4096)
            if not chunk:
                break
            logf.write(chunk)
            logf.flush()
            text = chunk.decode(errors="ignore")
            for line in text.replace("\r", "\n").splitlines():
                line = line.strip()
                if not line:
                    continue
                m = PROGRESS_RE.search(line)
                if m:
                    cur, total = int(m.group(1)), int(m.group(2))
                    j["progress"] = f"{cur}/{total} steps"
                    save_jobs()
                elif "Saved video" in line:
                    j["progress"] = "saving…"
                    save_jobs()

    rc = await proc.wait()
    if rc != 0:
        j["error"] = f"exit code {rc} (see {log_path})"
        return

    # Post-process: re-mux with faststart for universal browser playback
    out_path = OUTPUTS / out_name
    if out_path.exists():
        await _faststart(out_path)


async def _faststart(path: Path) -> None:
    """Re-encode the video with +faststart so HTML5 players don't choke."""
    tmp = path.with_suffix(".tmp.mp4")
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = "ffmpeg"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg, "-y", "-i", str(path),
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
        str(tmp),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    rc = await proc.wait()
    if rc == 0 and tmp.exists():
        tmp.replace(path)


class GenerateRequest(BaseModel):
    prompt: str
    seconds: float = 5.0
    aspect: str = "16:9"
    seed: int = 0
    negative: str | None = None
    model: str = "omni"  # "omni" | "ltx" | "flux"
    chain: int = 1       # only used for ltx — number of stitched segments
    width: int = 1024    # flux only
    height: int = 1024   # flux only
    steps: int = 28      # flux only


class FeedbackRequest(BaseModel):
    job_id: str
    thumb: str   # "up" | "down"
    note: str | None = None


FEEDBACK_FILE = STATE_DIR / "feedback.jsonl"


@app.post("/api/feedback")
async def api_feedback(req: FeedbackRequest):
    if req.thumb not in ("up", "down"):
        raise HTTPException(400, "thumb must be 'up' or 'down'")
    j = jobs.get(req.job_id)
    if not j:
        raise HTTPException(404, "unknown job_id")
    row = {
        "ts": datetime.now().isoformat(),
        "job_id": req.job_id,
        "topic": j.get("prompt"),
        "model": j.get("model"),
        "label": 1.0 if req.thumb == "up" else 0.0,
        "source": "user_thumb",
        "note": req.note,
        "output": j.get("output"),
    }
    with FEEDBACK_FILE.open("a") as f:
        f.write(json.dumps(row) + "\n")
    # Mirror onto the job so the UI can show the current vote.
    j["thumb"] = req.thumb
    save_jobs()
    return {"ok": True, "file": str(FEEDBACK_FILE)}


@app.get("/api/feedback")
async def api_feedback_list():
    if not FEEDBACK_FILE.exists():
        return []
    rows = []
    for line in FEEDBACK_FILE.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


@app.post("/api/generate")
async def api_generate(req: GenerateRequest):
    if not req.prompt.strip():
        raise HTTPException(400, "prompt is empty")
    jid = uuid.uuid4().hex[:12]
    j = {
        "id": jid,
        "prompt": req.prompt.strip(),
        "seconds": float(req.seconds),
        "aspect": req.aspect,
        "seed": int(req.seed),
        "negative": req.negative,
        "model": (req.model or "omni").lower(),
        "chain": max(1, int(req.chain)),
        "status": "queued",
        "created_at": datetime.now().isoformat(),
        "progress": "",
    }
    jobs[jid] = j
    save_jobs()
    await queue.put(jid)
    return j


@app.get("/api/jobs")
async def api_jobs():
    return sorted(jobs.values(), key=lambda x: x.get("created_at", ""), reverse=True)


@app.delete("/api/jobs/{jid}")
async def api_delete_job(jid: str):
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "not found")
    if j["status"] in ("queued", "running"):
        raise HTTPException(400, "cannot delete a queued/running job")
    out = j.get("output")
    if out:
        try:
            (OUTPUTS / out).unlink(missing_ok=True)
        except Exception:
            pass
    jobs.pop(jid, None)
    save_jobs()
    return {"deleted": jid}


_MEDIA_EXTS = {".mp4": "video", ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image"}


@app.get("/api/videos")
async def api_videos():
    """Legacy: returns only videos. Kept for older clients."""
    return sorted([f.name for f in OUTPUTS.glob("*.mp4")], reverse=True)


@app.get("/api/media")
async def api_media():
    """Unified list of generated media. Each entry has {name, kind}."""
    items = []
    for f in OUTPUTS.iterdir():
        if f.is_file() and f.suffix.lower() in _MEDIA_EXTS:
            items.append({"name": f.name, "kind": _MEDIA_EXTS[f.suffix.lower()],
                          "mtime": f.stat().st_mtime})
    items.sort(key=lambda x: -x["mtime"])
    for it in items: it.pop("mtime", None)
    return items


@app.get("/videos/{name}")
async def get_video(name: str):
    p = OUTPUTS / name
    if not p.exists() or ".." in name or "/" in name:
        raise HTTPException(404)
    # Let FileResponse infer mime; covers mp4/png/webp transparently.
    return FileResponse(p)


@app.get("/api/log/{jid}")
async def api_log(jid: str, tail: int = 60):
    j = jobs.get(jid)
    if not j or "log_file" not in j:
        raise HTTPException(404)
    p = Path(j["log_file"])
    if not p.exists():
        return JSONResponse({"lines": []})
    text = p.read_text(errors="ignore").replace("\r", "\n")
    lines = [l for l in text.splitlines() if l.strip()]
    return {"lines": lines[-tail:]}


@app.get("/", response_class=HTMLResponse)
async def index():
    return INDEX_HTML


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>omni · video generation</title>
<style>
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin:0; font: 14px/1.5 ui-monospace, Menlo, Consolas, monospace; background:#0b0e13; color:#d8dee9; }
header { padding: 18px 24px; border-bottom: 1px solid #1f2530; display:flex; justify-content:space-between; align-items:baseline; }
header h1 { margin:0; font-size: 16px; font-weight: 600; letter-spacing: .02em; }
header .sub { color:#6b7383; font-size: 12px; }
main { max-width: 1100px; margin: 0 auto; padding: 24px; display:grid; gap:24px; grid-template-columns: 1fr; }
@media (min-width: 900px) { main { grid-template-columns: 1fr 1.2fr; } }
.panel { background:#111621; border:1px solid #1f2530; border-radius:8px; padding:16px; }
.panel h2 { margin: 0 0 12px; font-size: 13px; color:#9aa4b6; font-weight:600; letter-spacing:.04em; text-transform:uppercase; }
textarea, input, select, button {
  font: inherit; color: inherit; background:#0b0e13; border:1px solid #2a3140;
  border-radius:6px; padding:8px 10px; width:100%;
}
textarea { resize: vertical; min-height: 84px; }
.row { display:flex; gap:8px; margin-bottom: 8px; flex-wrap:wrap; }
.row > * { flex: 1 1 0; }
label { font-size: 11px; color:#7a8597; letter-spacing:.03em; text-transform:uppercase; display:block; margin-bottom:4px; }
button.primary { background:#3b82f6; border-color:#3b82f6; color:#fff; cursor:pointer; font-weight:600; }
button.primary:hover { background:#2563eb; }
button.primary:disabled { background:#1f2530; color:#5b6577; border-color:#1f2530; cursor:default; }
button.ghost { background: transparent; cursor:pointer; }
button.ghost:hover { background:#1a2030; }
.job { padding:10px; border-bottom:1px solid #1a2030; display:flex; gap:10px; align-items:flex-start; }
.job:last-child { border-bottom:none; }
.job .body { flex:1 1 auto; min-width:0; }
.job .prompt { color:#d8dee9; word-break: break-word; }
.job .meta { color:#6b7383; font-size:12px; margin-top:4px; display:flex; gap:10px; flex-wrap:wrap; }
.tag { padding:1px 6px; border-radius:3px; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }
.tag.queued  { background:#2a3140; color:#9aa4b6; }
.tag.running { background:#1e3a5f; color:#7cb7ff; }
.tag.done    { background:#1e3f2c; color:#7cd99c; }
.tag.failed  { background:#3f1e1e; color:#ff8a8a; }
.empty { color:#5b6577; padding: 12px 0; text-align: center; }
video { width:100%; border-radius:6px; background:#000; }
.video-wrap { margin-bottom:14px; }
.video-name { color:#6b7383; font-size:12px; margin-top:4px; word-break: break-word; }
.thumbs { display:flex; gap:6px; margin-top:6px; align-items:center; }
.thumb { width:28px; height:28px; padding:0; border:1px solid #2a3140; background:#0b0e13; color:#7a8597; border-radius:4px; cursor:pointer; font-size:14px; line-height:1; }
.thumb:hover { background:#1a2030; color:#d8dee9; }
.thumb.up.active { background:#1e3f2c; color:#7cd99c; border-color:#7cd99c; }
.thumb.down.active { background:#3f1e1e; color:#ff8a8a; border-color:#ff8a8a; }
.thumb-prompt { color:#5b6577; font-size:11px; margin-left:6px; flex:1 1 auto; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.error { color:#ff8a8a; font-size:12px; margin-top:4px; white-space:pre-wrap; }
</style>
</head>
<body>
<header>
  <h1>omni</h1>
  <div class="sub">hunyuanvideo 1.5 · 4090 · ~15min/clip</div>
</header>
<main>
  <section class="panel">
    <h2>new generation</h2>
    <label>prompt</label>
    <textarea id="prompt" placeholder="A cat walking through a sunny garden, cinematic"></textarea>
    <div class="row" style="margin-top:8px;">
      <div>
        <label>model</label>
        <select id="model" onchange="updateFieldVisibility()">
          <option value="omni">omni · video · sharp · 5-7s</option>
          <option value="ltx">ltx · video · fast · 10-60s</option>
          <option value="flux">flux 2 · image · local</option>
        </select>
      </div>
      <div class="vid-only">
        <label>seconds</label>
        <input id="seconds" type="number" min="1" max="60" step="0.5" value="5"/>
      </div>
      <div class="img-only" style="display:none;">
        <label>width</label>
        <input id="width" type="number" min="256" max="2048" step="32" value="1024"/>
      </div>
      <div class="img-only" style="display:none;">
        <label>height</label>
        <input id="height" type="number" min="256" max="2048" step="32" value="1024"/>
      </div>
    </div>
    <div class="row">
      <div class="vid-only">
        <label>aspect</label>
        <select id="aspect">
          <option>16:9</option><option>9:16</option><option>1:1</option><option>4:3</option><option>3:4</option>
        </select>
      </div>
      <div>
        <label>seed</label>
        <input id="seed" type="number" value="0"/>
      </div>
      <div class="vid-only">
        <label>chain (ltx only)</label>
        <input id="chain" type="number" min="1" max="20" step="1" value="1" title="number of stitched segments via i2v on last frame"/>
      </div>
      <div class="img-only" style="display:none;">
        <label>steps</label>
        <input id="steps" type="number" min="1" max="50" step="1" value="28" title="flux: 28 typical; schnell uses 4"/>
      </div>
    </div>
    <button id="go" class="primary" style="margin-top:8px;">queue generation</button>

    <h2 style="margin-top:24px;">queue</h2>
    <div id="jobs"></div>
  </section>

  <section class="panel">
    <h2>videos</h2>
    <div id="videos"></div>
  </section>
</main>
<script>
const $ = s => document.querySelector(s);
const fmt = iso => iso ? new Date(iso).toLocaleString() : "";

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(r.status + " " + await r.text());
  return r.json();
}

// Cache last-rendered signatures so we skip needless DOM rewrites.
// Re-rendering is what kills scroll position and pauses playing videos.
let _lastJobsSig = "";
let _lastVideosSig = "";

function jobsSig(list) {
  // Only the fields the UI actually displays.
  return JSON.stringify(list.map(j => [
    j.id, j.status, j.progress, j.error, j.thumb, j.prompt
  ]));
}

function videosSig(list, jobs) {
  const byOutput = {};
  for (const j of jobs) if (j.output) byOutput[j.output] = [j.id, j.thumb, j.prompt];
  return JSON.stringify(list.map(m => [m.name, m.kind, byOutput[m.name] || null]));
}

function updateFieldVisibility() {
  const m = $("#model").value;
  const isImage = m === "flux";
  document.querySelectorAll(".vid-only").forEach(e => e.style.display = isImage ? "none" : "");
  document.querySelectorAll(".img-only").forEach(e => e.style.display = isImage ? "" : "none");
}

async function refreshJobs() {
  const list = await api("/api/jobs");
  const sig = jobsSig(list);
  if (sig === _lastJobsSig) return;
  _lastJobsSig = sig;

  const el = $("#jobs");
  if (!list.length) { el.innerHTML = '<div class="empty">no jobs</div>'; return; }
  el.innerHTML = list.map(j => `
    <div class="job">
      <span class="tag ${j.status}">${j.status}</span>
      <div class="body">
        <div class="prompt">${escape(j.prompt)}</div>
        <div class="meta">
          <span>${fmt(j.created_at)}</span>
          <span>${j.seconds}s · ${j.aspect}${j.seed?` · seed ${j.seed}`:""}</span>
          ${j.model ? `<span>${escape(j.model)}</span>` : ""}
          ${j.progress ? `<span>${escape(j.progress)}</span>` : ""}
        </div>
        ${j.error ? `<div class="error">${escape(j.error)}</div>` : ""}
      </div>
      ${j.status === "done" || j.status === "failed" ? `<button class="ghost" data-del="${j.id}" title="remove">×</button>` : ""}
    </div>`).join("");
  el.querySelectorAll("[data-del]").forEach(b => b.addEventListener("click", async () => {
    await fetch("/api/jobs/" + b.dataset.del, { method: "DELETE" });
    // Force a re-fetch since we just mutated state.
    _lastJobsSig = ""; _lastVideosSig = "";
    refreshJobs(); refreshVideos();
  }));
}

async function refreshVideos() {
  const [list, allJobs] = await Promise.all([api("/api/media"), api("/api/jobs")]);
  const sig = videosSig(list, allJobs);
  const el = $("#videos");

  // Fast path: video set unchanged. Only sync thumb-button state in place
  // (no DOM rewrites — playback, scroll, focus all preserved).
  if (sig === _lastVideosSig) {
    syncThumbState(allJobs);
    return;
  }
  _lastVideosSig = sig;

  const byOutput = {};
  for (const j of allJobs) if (j.output) byOutput[j.output] = j;

  if (!list.length) { el.innerHTML = '<div class="empty">nothing yet</div>'; return; }
  el.innerHTML = list.map(m => {
    const name = m.name;
    const kind = m.kind;
    const job = byOutput[name];
    const jobId = job?.id;
    const thumb = job?.thumb;
    const upActive = thumb === "up" ? "active" : "";
    const dnActive = thumb === "down" ? "active" : "";
    const thumbsHtml = jobId ? `
      <div class="thumbs" data-thumbs-for="${jobId}">
        <button class="thumb up ${upActive}" data-vote-up="${jobId}" title="thumbs up">▲</button>
        <button class="thumb down ${dnActive}" data-vote-down="${jobId}" title="thumbs down">▼</button>
        <span class="thumb-prompt">${escape(job.prompt || "")}</span>
      </div>` : "";
    const mediaTag = kind === "image"
      ? `<img src="/videos/${encodeURIComponent(name)}" loading="lazy" style="width:100%;border-radius:6px;background:#000;"/>`
      : `<video controls preload="metadata" src="/videos/${encodeURIComponent(name)}"></video>`;
    return `
    <div class="video-wrap" data-output="${escape(name)}">
      ${mediaTag}
      <div class="video-name">${escape(name)}</div>
      ${thumbsHtml}
    </div>`;
  }).join("");
  // Bind vote buttons
  el.querySelectorAll("[data-vote-up], [data-vote-down]").forEach(b => {
    b.addEventListener("click", async () => {
      const up = b.hasAttribute("data-vote-up");
      const jid = up ? b.dataset.voteUp : b.dataset.voteDown;
      try {
        await api("/api/feedback", {
          method:"POST", headers:{"Content-Type":"application/json"},
          body: JSON.stringify({ job_id: jid, thumb: up ? "up" : "down" })
        });
        // Update locally without a full re-render.
        const wrap = b.closest(".thumbs");
        wrap?.querySelector(".thumb.up")?.classList.toggle("active", up);
        wrap?.querySelector(".thumb.down")?.classList.toggle("active", !up);
        _lastJobsSig = "";  // jobs include thumb; force next poll to pick it up
      } catch (e) { alert(e.message); }
    });
  });
}

function syncThumbState(jobs) {
  // In-place update of the up/down active classes without touching <video>.
  for (const j of jobs) {
    if (!j.id) continue;
    const wrap = document.querySelector(`[data-thumbs-for="${j.id}"]`);
    if (!wrap) continue;
    const up = wrap.querySelector(".thumb.up");
    const dn = wrap.querySelector(".thumb.down");
    if (up) up.classList.toggle("active", j.thumb === "up");
    if (dn) dn.classList.toggle("active", j.thumb === "down");
  }
}

function escape(s) {
  return (s ?? "").toString().replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

$("#go").addEventListener("click", async () => {
  const prompt = $("#prompt").value.trim();
  if (!prompt) return;
  $("#go").disabled = true;
  try {
    await api("/api/generate", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({
        prompt,
        seconds: parseFloat($("#seconds").value),
        aspect: $("#aspect").value,
        seed: parseInt($("#seed").value || "0"),
        model: $("#model").value,
        chain: parseInt($("#chain").value || "1"),
      })
    });
    $("#prompt").value = "";
    refreshJobs();
  } catch (e) { alert(e.message); }
  finally { $("#go").disabled = false; }
});

setInterval(() => { refreshJobs(); refreshVideos(); }, 5000);
refreshJobs(); refreshVideos();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.environ.get("OMNI_HOST", "127.0.0.1"),
        port=int(os.environ.get("OMNI_PORT", "8000")),
        log_level="info",
    )
