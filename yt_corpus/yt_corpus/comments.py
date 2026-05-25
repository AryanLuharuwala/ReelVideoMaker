"""
Scrape YouTube comments for every ingested video. These become the raw
signal for the verifier model: which moments in a tutorial got audience
praise, confusion, or pushback.

yt-dlp ships a comments extractor; we drive it offline (no API key).

Per video, writes <vdir>/comments.json:
  {
    "video_id": str,
    "fetched_at": iso8601,
    "comments": [
       {"id": str, "text": str, "author": str, "likes": int,
        "is_reply": bool, "parent": str|null,
        "time_text": "3 weeks ago",  # yt-dlp string
        "timestamp": int | null      # unix epoch if available
       },
       ...
    ]
  }

This file plus transcript.json + scenes.json + scene_captions.json is everything
the verifier needs to learn what users react well to.
"""
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def _yt_dlp_path() -> str:
    import shutil
    p = shutil.which("yt-dlp")
    if not p:
        raise RuntimeError("yt-dlp not on PATH")
    return p


def scrape_comments(vdir: str | Path, *, max_comments: int = 1000,
                    max_replies_per_thread: int = 20) -> dict:
    vdir = Path(vdir)
    info = json.loads((vdir / "info.json").read_text())
    url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={vdir.name}"

    # yt-dlp comment-extractor options.
    # max-comments format: max,max-replies,max-comments-per-thread,..
    args = [
        _yt_dlp_path(),
        "--skip-download",
        "--write-comments",
        "--dump-single-json",
        "--extractor-args", f"youtube:max_comments={max_comments},{max_replies_per_thread},all,all;comment_sort=top",
        "--no-warnings",
        url,
    ]
    raw = subprocess.check_output(args, text=True)
    blob = json.loads(raw)

    cleaned = []
    for c in blob.get("comments") or []:
        cleaned.append({
            "id": c.get("id"),
            "text": (c.get("text") or "").strip(),
            "author": c.get("author"),
            "likes": int(c.get("like_count") or 0),
            "is_reply": bool(c.get("parent") and c.get("parent") != "root"),
            "parent": c.get("parent") if c.get("parent") != "root" else None,
            "time_text": c.get("_time_text"),
            "timestamp": c.get("timestamp"),
        })

    out = {
        "video_id": vdir.name,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "n_comments": len(cleaned),
        "comments": cleaned,
    }
    (vdir / "comments.json").write_text(json.dumps(out, indent=2))
    return out
