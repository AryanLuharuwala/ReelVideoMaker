#!/usr/bin/env python3
"""
yt_corpus CLI.

Stages:
  ingest      one URL or a channel/playlist URL
  transcribe  YouTube captions if present, else faster-whisper
  scenes      scene-split + keyframe per scene
  caption     VLM (Qwen2.5-VL) describes each keyframe   [rtxserver only]
  index       aggregate all per-video JSONs into out/corpus/corpus.json
  remix       topic → script → final video stitched from corpus clips

Examples:
  python cli.py ingest https://youtu.be/dQw4w9WgXcQ --root out/corpus
  python cli.py ingest https://www.youtube.com/@3blue1brown --root out/corpus --max 30
  python cli.py transcribe out/corpus
  python cli.py scenes out/corpus
  python cli.py caption out/corpus           # heavy; on rtxserver
  python cli.py index out/corpus
  python cli.py remix "Backpropagation, intuitively" --corpus out/corpus --out out/bp.mp4
"""
import argparse
import json
import sys
from pathlib import Path

from yt_corpus import (
    ingest_url, ingest_channel, transcribe, extract_keyframes,
    build_corpus, Corpus, compose_from_script,
)
from yt_corpus.script_writer import write_script


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("ingest")
    p_in.add_argument("url")
    p_in.add_argument("--root", default="out/corpus")
    p_in.add_argument("--max", type=int, default=50, help="for channel/playlist URLs")

    p_tr = sub.add_parser("transcribe")
    p_tr.add_argument("root")
    p_tr.add_argument("--model", default="base", help="faster-whisper model size")

    p_sc = sub.add_parser("scenes")
    p_sc.add_argument("root")

    p_cap = sub.add_parser("caption")
    p_cap.add_argument("root")
    p_cap.add_argument("--model", default=None)

    p_co = sub.add_parser("comments")
    p_co.add_argument("root")
    p_co.add_argument("--max", type=int, default=1000)

    p_ix = sub.add_parser("index")
    p_ix.add_argument("root")

    p_rx = sub.add_parser("remix")
    p_rx.add_argument("topic")
    p_rx.add_argument("--corpus", default="out/corpus")
    p_rx.add_argument("--out", default="out/remix.mp4")
    p_rx.add_argument("--backend", default="claude", choices=["claude", "local"])
    p_rx.add_argument("--script-out", default=None, help="also write the script JSON here")

    args = ap.parse_args()

    if args.cmd == "ingest":
        if "/watch?" in args.url or "youtu.be/" in args.url:
            d = ingest_url(args.url, root=args.root)
            print(d)
        else:
            for d in ingest_channel(args.url, root=args.root, max_videos=args.max):
                print(d)

    elif args.cmd == "transcribe":
        for vdir in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
            print(f"[transcribe] {vdir.name}")
            transcribe(vdir, whisper_model=args.model)

    elif args.cmd == "scenes":
        for vdir in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
            print(f"[scenes] {vdir.name}")
            extract_keyframes(vdir)

    elif args.cmd == "caption":
        from yt_corpus.vlm_caption import caption_keyframes
        for vdir in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
            print(f"[caption] {vdir.name}")
            caption_keyframes(vdir, model_path=args.model)

    elif args.cmd == "comments":
        from yt_corpus.comments import scrape_comments
        for vdir in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
            print(f"[comments] {vdir.name}")
            try:
                r = scrape_comments(vdir, max_comments=args.max)
                print(f"  → {r['n_comments']} comments")
            except Exception as e:
                print(f"  FAIL: {e}")

    elif args.cmd == "index":
        c = build_corpus(args.root)
        print(f"clips: {len(c.clips)}  ->  {Path(args.root)/'corpus.json'}")

    elif args.cmd == "remix":
        corpus_path = Path(args.corpus) / "corpus.json"
        corpus = Corpus.load(corpus_path) if corpus_path.exists() else build_corpus(args.corpus)
        script = write_script(args.topic, corpus, backend=args.backend)
        if args.script_out:
            Path(args.script_out).write_text(json.dumps(script, indent=2))
        out = compose_from_script(script, args.out)
        print(f"saved: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
