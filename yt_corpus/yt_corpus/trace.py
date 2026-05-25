"""
Append-only JSONL logger for every Claude call.

The whole point: every time you (or the pipeline) ask Claude to write a remix
script, we capture the (system, user, assistant) triple. Later you feed those
rows straight into LoRA fine-tuning (yt_corpus.slm.train_lora) to distill
Claude into the local SLM — without ever doing a separate "bootstrap" run.

Default location: ./traces/claude.jsonl (relative to CWD).
Override with TRAINING_TRACE_PATH. Set TRAINING_TRACE_DISABLE=1 to turn off.
"""
import json
import os
import time
from pathlib import Path


def trace_path() -> Path | None:
    if os.environ.get("TRAINING_TRACE_DISABLE") in {"1", "true", "yes"}:
        return None
    return Path(os.environ.get("TRAINING_TRACE_PATH", "traces/claude.jsonl"))


def log_call(*, task: str, system: str, user: str, assistant: str,
             model: str | None = None, extra: dict | None = None) -> None:
    p = trace_path()
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.time(),
        "task": task,
        "model": model,
        "messages": [
            {"role": "system",    "content": system},
            {"role": "user",      "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }
    if extra:
        row["extra"] = extra
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")
