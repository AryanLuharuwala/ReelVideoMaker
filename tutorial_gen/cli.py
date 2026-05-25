#!/usr/bin/env python3
"""
CLI wrapper.

Examples:
  python cli.py --topic "Understanding useEffect in React"
  python cli.py --topic "Big-O notation" --out out/big-o --voice nova
  python cli.py --storyboard out/big-o/storyboard.json --out out/big-o  # re-render only
"""
import argparse
import json
import sys
from pathlib import Path

from tutorial_gen import generate


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--topic", type=str, help="topic to generate a storyboard for")
    g.add_argument("--storyboard", type=str, help="path to existing storyboard JSON")
    ap.add_argument("--source", action="append", default=[],
                    help="grounding source: arxiv:ID | url:URL | yt:VIDEO_ID | text:PATH "
                         "(may be repeated). When given, Claude runs in edit-only mode.")
    ap.add_argument("--out", type=str, default="out/tutorial")
    ap.add_argument("--voice", type=str, default="alloy")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--llm", type=str, default="claude-sonnet-4-6")
    args = ap.parse_args()

    sb = None
    if args.storyboard:
        sb = json.loads(Path(args.storyboard).read_text())

    out = generate(
        topic=args.topic,
        storyboard=sb,
        sources=args.source or None,
        out_dir=args.out,
        voice=args.voice,
        fps=args.fps,
        llm_model=args.llm,
    )
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
