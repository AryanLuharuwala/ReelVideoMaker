"""
Grounded storyboard generation.

Unlike storyboard.py (which lets Claude freelance), this mode:

1. Passes a list of GroundingChunks (from sources/) to Claude as the ONLY
   factual material it may rely on.
2. Forces every slide to carry a `citations: [chunk_id, ...]` field. Slides
   without citations are rejected.
3. Every narration sentence must be derivable from the cited chunks. We don't
   *enforce* that statistically here — that's the verifier's job — but the
   system prompt makes it explicit and the cited chunks are present so a
   downstream fidelity check can compare.

Output schema is the same as storyboard.py PLUS:

  slide.citations = ["arxiv:2301.12345#abs", "url:abc12345#p2", ...]

The compositor doesn't need to know about citations — they're metadata for
the verifier and for rendering footnote-style attribution if you want.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from .sources import GroundingChunk


GROUNDED_SYSTEM_PROMPT = """You are a tutorial scriptwriter operating in GROUNDED EDIT-ONLY mode.

You will be given a TOPIC and a CORPUS of grounding chunks (verified material from
papers, docs, YouTube transcripts, or user-provided text). Each chunk has a chunk_id.

Your job is NOT to write a tutorial from your own knowledge. Your job is to:

1. Decide which 6-12 grounding chunks tell the clearest story about the topic, in order.
2. For each chosen chunk, write a slide whose narration is an EDIT of that chunk's text:
   tightened, smoothed, made conversational — but factually constrained to its content.
3. Every slide MUST have a `citations` array listing the chunk_ids it draws from.

Hard rules:
- If the corpus does not cover something, do not invent it. Skip that idea.
- Code, math, and diagram contents must appear verbatim in some cited chunk
  (you may reformat indentation, but not change tokens).
- Narration may rephrase but must remain factually faithful. Don't add claims
  the chunks do not support.
- A slide's `citations` must list the chunk_id(s) actually used for that slide.
  Empty citations = invalid slide.
- Output ONLY a JSON object. No markdown fences.

Schema (same as the un-grounded storyboard plus `citations` on every slide):
{
  "title": str,
  "slides": [
    { "type": "title" | "bullets" | "code" | "math" | "diagram",
      "title"?: str, "subtitle"?: str, "bullets"?: [str],
      "code"?: str, "language"?: str,
      "math"?: str, "note"?: str, "mermaid"?: str,
      "narration": str,
      "citations": [chunk_id, ...]   // required, non-empty
    }
  ]
}"""


def _corpus_block(chunks: list[GroundingChunk], char_budget: int = 40_000) -> str:
    """Pack chunks into a flat list, truncating individually if needed."""
    parts: list[str] = []
    spent = 0
    for c in chunks:
        block = c.to_prompt_block()
        if spent + len(block) > char_budget:
            # truncate this and stop
            remaining = char_budget - spent
            if remaining > 200:
                parts.append(block[:remaining] + "\n…[truncated]")
            break
        parts.append(block)
        spent += len(block)
    return "\n".join(parts)


def grounded_storyboard_for(
    topic: str,
    chunks: list[GroundingChunk],
    *,
    model: str = "claude-sonnet-4-6",
    use_oauth: bool | None = None,
) -> dict[str, Any]:
    """Edit-only storyboard generation. Returns the parsed JSON dict.

    Raises ValueError if Claude returned slides without citations.
    """
    from loom_anthropic import AnthropicProvider, oauth
    from .trace import log_call

    if not chunks:
        raise ValueError("grounded_storyboard_for requires at least one chunk")

    if use_oauth is None:
        use_oauth = bool(os.environ.get("CLAUDE_CODE_OAUTH") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
    if use_oauth:
        oauth.enable()

    user_msg = (
        f"TOPIC: {topic}\n\n"
        f"CORPUS (use only these chunk_ids in citations):\n\n"
        f"{_corpus_block(chunks)}\n\n"
        "Produce the grounded storyboard JSON now. Every slide must include a "
        "non-empty `citations` array referencing chunk_ids from the corpus above."
    )

    provider = AnthropicProvider(model=model)
    resp = provider.complete(
        system=GROUNDED_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=6000,
    )
    raw = (resp.text or "").strip()
    log_call(
        task="tutorial_grounded",
        system=GROUNDED_SYSTEM_PROMPT,
        user=user_msg, assistant=raw, model=model,
        extra={"topic": topic, "n_chunks": len(chunks)},
    )
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    storyboard = json.loads(raw)

    # Validate: every slide must cite.
    valid_ids = {c.chunk_id for c in chunks}
    bad = []
    for i, s in enumerate(storyboard.get("slides", [])):
        cites = s.get("citations") or []
        if not cites:
            bad.append(f"slide {i+1} ({s.get('type')}): no citations")
        else:
            unknown = [c for c in cites if c not in valid_ids]
            if unknown:
                bad.append(f"slide {i+1}: unknown chunk_ids {unknown}")
    if bad:
        raise ValueError("Grounded storyboard validation failed:\n  " + "\n  ".join(bad))

    return storyboard
