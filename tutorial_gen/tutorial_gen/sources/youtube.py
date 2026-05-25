"""
Use an already-ingested YouTube video from yt_corpus as a grounding source.

spec: 'yt:VIDEO_ID' (must have been run through yt_corpus ingest+transcribe+scenes
                    so that .../<VIDEO_ID>/info.json, transcript.json, scenes.json exist)

Each clip-level scene becomes one GroundingChunk: visible visual_kind +
transcript text for that time window. Keyframe path is exposed in metadata so
the compositor can reuse the actual frame as a slide image if you want.

We look for the video dir in (in order):
  $YT_CORPUS_ROOT/<id>/
  /var/tmp/nishkal/aryan/yt_corpus/<id>/   (rtxserver default)
  ./out/corpus/<id>/
  ../yt_corpus/out/corpus/<id>/
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _candidate_roots() -> list[Path]:
    env = os.environ.get("YT_CORPUS_ROOT")
    roots = [Path(env)] if env else []
    roots.extend([
        Path("/var/tmp/nishkal/aryan/yt_corpus"),
        Path("out/corpus"),
        Path("../yt_corpus/out/corpus"),
        Path("../../yt_corpus/out/corpus"),
    ])
    return roots


def _find_video_dir(video_id: str) -> Path | None:
    for root in _candidate_roots():
        p = root / video_id
        if p.is_dir() and (p / "info.json").exists():
            return p
    return None


def fetch(video_id: str) -> list:
    from . import GroundingChunk

    vdir = _find_video_dir(video_id)
    if vdir is None:
        raise FileNotFoundError(
            f"YouTube video {video_id} not found in any known yt_corpus root. "
            f"Run `yt_corpus/cli.py ingest <url>` first, or set YT_CORPUS_ROOT."
        )

    info = json.loads((vdir / "info.json").read_text())
    trans = json.loads((vdir / "transcript.json").read_text()) if (vdir / "transcript.json").exists() else {"segments": []}
    scenes = json.loads((vdir / "scenes.json").read_text()) if (vdir / "scenes.json").exists() else []
    cap_p = vdir / "scene_captions.json"
    caps = {c["id"]: c for c in json.loads(cap_p.read_text())} if cap_p.exists() else {}
    title = info.get("title", video_id)
    channel = info.get("uploader", "")

    chunks = []
    for sc in scenes:
        a, b = sc["start"], sc["end"]
        seg_text = " ".join(s["text"] for s in trans.get("segments", [])
                            if s["end"] >= a and s["start"] <= b).strip()
        cap = caps.get(sc["id"], {})
        chunk_text_parts = []
        if cap.get("visual_kind"):
            chunk_text_parts.append(f"On-screen: {cap['visual_kind']} — {cap.get('caption','')}".strip())
        if cap.get("ocr"):
            chunk_text_parts.append(f"Visible text: {cap['ocr']}")
        if seg_text:
            chunk_text_parts.append(f"Narration: {seg_text}")
        if not chunk_text_parts:
            continue

        chunks.append(GroundingChunk(
            chunk_id=f"yt:{video_id}#{sc['id']:04d}",
            source_kind="youtube",
            source_id=video_id,
            title=f"{title} — {channel} [{int(a)}s-{int(b)}s]",
            text="\n".join(chunk_text_parts),
            metadata={
                "url": info.get("webpage_url"),
                "start": a, "end": b,
                "frame_path": str(vdir / "keyframes" / sc.get("frame", "")),
                "video_path": str(vdir / "video.mp4"),
            },
        ))
    return chunks
