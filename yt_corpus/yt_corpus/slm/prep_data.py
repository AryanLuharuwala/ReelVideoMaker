"""
Build a JSONL fine-tuning dataset for the SLM.

Approach: BOOTSTRAP from Claude.
  - For each topic in topics.txt, retrieve top-k candidates from the corpus,
    call write_script() with backend="claude", and store the (prompt, completion) pair.
  - The SLM learns to imitate Claude's clip-selection + narration-writing behavior
    on YOUR specific corpus, so at inference time you can run locally on the 4090.

Output: out.jsonl with rows like
  {"messages": [
     {"role":"system","content":"<SYSTEM_PROMPT>"},
     {"role":"user","content":"<user message: topic + candidates>"},
     {"role":"assistant","content":"<script JSON>"}
  ]}

Run:
  python -m yt_corpus.slm.prep_data --corpus out/corpus --topics topics.txt --out data/train.jsonl
"""
import argparse
import json
from pathlib import Path

from yt_corpus.index import Corpus
from yt_corpus.script_writer import write_script, SYSTEM_PROMPT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="root dir produced by ingest+keyframes+caption pipeline")
    ap.add_argument("--topics", required=True, help="newline-separated list of topics to generate training data for")
    ap.add_argument("--out", required=True, help="output .jsonl")
    ap.add_argument("--k", type=int, default=24)
    args = ap.parse_args()

    corpus_path = Path(args.corpus) / "corpus.json"
    if not corpus_path.exists():
        from yt_corpus.index import build_corpus
        corpus = build_corpus(args.corpus)
    else:
        corpus = Corpus.load(corpus_path)

    topics = [t.strip() for t in Path(args.topics).read_text().splitlines() if t.strip() and not t.startswith("#")]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_ok, n_fail = 0, 0
    with out_path.open("w") as f:
        for topic in topics:
            try:
                hits = corpus.search(topic, k=args.k)
                if not hits:
                    n_fail += 1
                    print(f"[skip] {topic}: no hits")
                    continue
                candidates = [
                    {"video_id": c["video_id"], "channel": c["channel"],
                     "video_path": c["video_path"], "start": c["start"], "end": c["end"],
                     "visual_kind": c["visual_kind"], "visual_caption": c["visual_caption"],
                     "transcript": c["transcript"][:600]}
                    for _, c in hits
                ]
                user_msg = (
                    f"TOPIC: {topic}\n\n"
                    "CANDIDATE CLIPS (use only these — copy their video_path/start/end verbatim):\n"
                    + json.dumps(candidates, indent=2)
                    + "\n\nProduce the remix script JSON now."
                )
                script = write_script(topic, corpus, k_candidates=args.k, backend="claude")
                row = {"messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": json.dumps(script, indent=2)},
                ]}
                f.write(json.dumps(row) + "\n")
                f.flush()
                n_ok += 1
                print(f"[ok] {topic}")
            except Exception as e:
                n_fail += 1
                print(f"[fail] {topic}: {e}")

    print(f"\nwrote {n_ok} examples ({n_fail} failed) → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
