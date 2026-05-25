"""
Download YouTube videos + metadata using the AryanLuharuwala/yt-dlp fork.

Per video, produces inside <root>/<video_id>/:
  video.mp4
  audio.m4a            (extracted separately for faster whisper)
  info.json            (yt-dlp -j dump; title, channel, chapters, description)
  captions.en.vtt      (if YouTube has them; else absent)
"""
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _yt_dlp() -> str:
    if not shutil.which("yt-dlp"):
        raise RuntimeError("yt-dlp not on PATH. `pip install -r requirements.txt` first.")
    return "yt-dlp"


def ingest_url(url: str, root: str | Path = "out/corpus") -> Path:
    """Download a single video. Returns the per-video directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    # Stage 1: just dump info to learn the id without downloading.
    meta = subprocess.check_output(
        [_yt_dlp(), "-j", "--no-warnings", url],
        text=True,
    )
    info = json.loads(meta.splitlines()[0])
    vid = info.get("id")
    if not vid:
        raise RuntimeError(f"yt-dlp gave no id for {url}")

    vdir = root / vid
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "info.json").write_text(json.dumps(info, indent=2, default=str))

    # Stage 2: pull video, audio, captions in one go.
    out_tpl = str(vdir / "%(id)s.%(ext)s")
    subprocess.run(
        [_yt_dlp(),
         "-f", "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4]/best",
         "--merge-output-format", "mp4",
         "--write-subs", "--write-auto-subs", "--sub-langs", "en.*",
         "--sub-format", "vtt/best",
         "--extract-audio", "--keep-video",
         "--audio-format", "m4a",
         "-o", out_tpl,
         "--no-warnings",
         url],
        check=True,
    )

    # Normalize filenames.
    for f in vdir.glob(f"{vid}.*"):
        if f.suffix == ".mp4":
            f.rename(vdir / "video.mp4")
        elif f.suffix == ".m4a":
            f.rename(vdir / "audio.m4a")
        elif "en" in f.name and f.suffix == ".vtt":
            f.rename(vdir / "captions.en.vtt")
    return vdir


def ingest_channel(url: str, root: str | Path = "out/corpus", *, max_videos: int = 50) -> list[Path]:
    """Download up to N videos from a channel / playlist URL."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    # Enumerate first so we can show count + cap.
    listing = subprocess.check_output(
        [_yt_dlp(), "--flat-playlist", "--print", "%(id)s", "-I", f":{max_videos}",
         "--no-warnings", url],
        text=True,
    )
    ids = [i.strip() for i in listing.splitlines() if i.strip()]
    out_dirs: list[Path] = []
    for vid in ids:
        try:
            d = ingest_url(f"https://www.youtube.com/watch?v={vid}", root=root)
            out_dirs.append(d)
        except Exception as e:
            print(f"[ingest] {vid}: FAIL  {e}")
    return out_dirs
