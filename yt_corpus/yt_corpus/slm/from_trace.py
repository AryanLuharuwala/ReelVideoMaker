"""
Convert the live trace log (traces/claude.jsonl, written by every Claude call)
into a clean SFT JSONL ready for slm/train_lora.py.

This means you don't need to run a separate `prep_data.py` bootstrap — every
real remix you've already done is automatically training data.

Run:
  python -m yt_corpus.slm.from_trace --trace traces/claude.jsonl --out data/train.jsonl
"""
import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="traces/claude.jsonl")
    ap.add_argument("--out", default="data/train.jsonl")
    ap.add_argument("--task-filter", default="yt_corpus_remix",
                    help="only include rows whose 'task' field matches (substring)")
    args = ap.parse_args()

    src = Path(args.trace)
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    n_in = n_out = 0
    with src.open() as fi, dst.open("w") as fo:
        for line in fi:
            n_in += 1
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if args.task_filter and args.task_filter not in (row.get("task") or ""):
                continue
            # SFTTrainer-friendly shape: just the messages.
            fo.write(json.dumps({"messages": row["messages"]}) + "\n")
            n_out += 1
    print(f"wrote {n_out}/{n_in} rows to {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
