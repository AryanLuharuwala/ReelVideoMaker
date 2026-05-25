"""
Turn YouTube comments + scene metadata into preference training rows.

Heuristic v0:
  - Per scene, gather comments whose timestamp lies in [scene.start, scene.end+5s]
  - For comments without per-scene timestamps, fall back to whole-video like-weighted sentiment
  - Sentiment score = simple VADER (no model needed) weighted by log(1+likes)
  - For each generated storyboard that used a source clip, we attach the soft
    label `sigmoid(scene_sentiment)` as the slide-level preference signal

This gives us a "transfer" preference dataset *before* we collect a single
user thumb on our generated tutorials. The verifier learns from how audiences
reacted to the SOURCE clips, then we fine-tune on our own thumbs later.

Run:
  python -m verifier.prep_comments \
      --corpus /path/to/yt_corpus/out/corpus \
      --traces /path/to/tutorial_gen/traces/claude.jsonl \
      --out data/pref_yt.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


# VADER-style mini lexicon. Enough for v0; replace with vaderSentiment / a model later.
_POS = {"great", "excellent", "love", "awesome", "amazing", "perfect", "best", "clear",
        "helpful", "useful", "brilliant", "exactly", "yes", "this", "saved", "finally", "thank"}
_NEG = {"bad", "wrong", "confusing", "unclear", "boring", "slow", "useless", "skip",
        "outdated", "incorrect", "misleading", "broken", "broken", "fix", "stop"}


def _sentiment(text: str) -> float:
    toks = re.findall(r"[a-zA-Z']+", text.lower())
    p = sum(1 for t in toks if t in _POS)
    n = sum(1 for t in toks if t in _NEG)
    if p + n == 0:
        return 0.0
    return (p - n) / (p + n)


def _scene_sentiment(comments: list[dict], scene_start: float, scene_end: float) -> tuple[float, int]:
    """Return (weighted_sentiment in [-1,1], n_matched_comments)."""
    matched = []
    for c in comments:
        ts = c.get("timestamp")
        # Whether the comment includes a video timestamp tag like "1:23"
        ts_re = re.search(r"(\d+):(\d{2})", c.get("text", ""))
        in_scene = False
        if ts_re:
            mm, ss = int(ts_re.group(1)), int(ts_re.group(2))
            t = mm * 60 + ss
            in_scene = scene_start - 1 <= t <= scene_end + 5
        if in_scene:
            matched.append(c)
    # If nothing matched by timestamp, fall back to ALL comments for the video.
    pool = matched if matched else comments
    num = den = 0.0
    for c in pool:
        w = math.log1p(c.get("likes", 0))
        s = _sentiment(c.get("text", ""))
        num += w * s
        den += w
    return (num / den if den else 0.0), len(matched)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="yt_corpus root with per-video dirs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    root = Path(args.corpus)
    for vdir in sorted(p for p in root.iterdir() if p.is_dir()):
        info_p = vdir / "info.json"
        com_p = vdir / "comments.json"
        sc_p = vdir / "scenes.json"
        if not (info_p.exists() and com_p.exists() and sc_p.exists()):
            continue
        info = json.loads(info_p.read_text())
        comments = json.loads(com_p.read_text()).get("comments", [])
        scenes = json.loads(sc_p.read_text())
        for sc in scenes:
            sent, n = _scene_sentiment(comments, sc["start"], sc["end"])
            # Map sentiment in [-1,1] to label in [0,1]
            label = (sent + 1.0) / 2.0
            rows.append({
                "video_id": vdir.name,
                "scene_id": sc["id"],
                "start": sc["start"], "end": sc["end"],
                "title": info.get("title"),
                "channel": info.get("uploader"),
                "label": label,
                "n_matched_comments": n,
                "source": "yt_comments",
            })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} preference rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
