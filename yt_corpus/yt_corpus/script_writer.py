"""
Topic + Corpus → a "remix script" the compositor can execute.

Two backends:
  - claude  : use loom_anthropic.AnthropicProvider
              (ANTHROPIC_API_KEY, or oauth.enable() for Claude Code session)
  - local   : call a locally-served SLM via OpenAI-compatible API
              (e.g. vLLM / TGI / llama.cpp server on the rtxserver)
              set LOCAL_SLM_URL = http://127.0.0.1:8080/v1
              set LOCAL_SLM_MODEL = qwen2.5-3b-tutorial-lora
"""
import json
import os
import re
from typing import Any

from loom_anthropic import AnthropicProvider, oauth

from .index import Corpus
from .trace import log_call

SYSTEM_PROMPT = """You are a tutorial-script remixer. You will:

1. Read a TOPIC and a list of candidate CLIPS from a corpus of real YouTube tutorial videos.
   Each clip has: video_id, channel, transcript text, visual_kind, visual_caption.
2. Plan a short tutorial (~2-4 minutes, 6-12 sections) about the TOPIC.
3. For each section, write NEW narration (your own words; conversational, 25-60 words)
   AND choose ONE clip from the candidate list whose VISUALS match what you're saying.
   You can pick the same clip twice if it best matches.
4. Output STRICT JSON only. No markdown.

Schema:
{
  "title": str,
  "voice": "alloy" | "nova" | "shimmer" | "echo" | "onyx" | "fable",
  "sections": [
    {"narration": str,
     "clip": {"video_id": str, "start": float, "end": float, "video_path": str}}
  ]
}

Rules:
- Narration must NOT reference the source video ("as you can see here", "in this clip").
  Speak as if the visuals are your own.
- Pick clips whose visual_kind is screen_recording_code/slide/diagram when explaining
  technical content, and talking_head/demo only for intro/conclusion.
- Keep section narration ~30 words on average."""


def _claude(prompt: str, *, model: str = "claude-sonnet-4-6", use_oauth: bool | None = None,
            task: str = "yt_corpus_remix") -> str:
    if use_oauth is None:
        use_oauth = bool(os.environ.get("CLAUDE_CODE_OAUTH") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
    if use_oauth:
        oauth.enable()
    provider = AnthropicProvider(model=model)
    resp = provider.complete(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=4000,
    )
    text = (resp.text or "").strip()
    log_call(task=task, system=SYSTEM_PROMPT, user=prompt, assistant=text, model=model)
    return text


def _local(prompt: str) -> str:
    """Hit a local OpenAI-compatible endpoint (vLLM/TGI/llama.cpp)."""
    from openai import OpenAI
    cli = OpenAI(base_url=os.environ.get("LOCAL_SLM_URL", "http://127.0.0.1:8080/v1"),
                 api_key="local")
    r = cli.chat.completions.create(
        model=os.environ.get("LOCAL_SLM_MODEL", "qwen2.5-3b-tutorial-lora"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_tokens=3000, temperature=0.3,
    )
    return r.choices[0].message.content.strip()


def _coerce_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*", "", text).strip()
    text = re.sub(r"\s*```$", "", text).strip()
    return json.loads(text)


def write_script(topic: str, corpus: Corpus, *,
                 k_candidates: int = 24, backend: str = "claude") -> dict[str, Any]:
    """Retrieve relevant clips, hand to the LLM, parse JSON, return the script dict
    (ready to feed into compose.compose_from_script)."""
    hits = corpus.search(topic, k=k_candidates)
    if not hits:
        raise RuntimeError("No matching clips in corpus. Ingest more videos first.")

    candidates = [
        {
            "video_id": c["video_id"],
            "channel": c["channel"],
            "video_path": c["video_path"],
            "start": c["start"], "end": c["end"],
            "visual_kind": c["visual_kind"],
            "visual_caption": c["visual_caption"],
            "transcript": c["transcript"][:600],
        }
        for _, c in hits
    ]
    user_msg = (
        f"TOPIC: {topic}\n\n"
        "CANDIDATE CLIPS (use only these — copy their video_path/start/end verbatim):\n"
        + json.dumps(candidates, indent=2)
        + "\n\nProduce the remix script JSON now."
    )
    raw = _claude(user_msg) if backend == "claude" else _local(user_msg)
    script = _coerce_json(raw)
    return script
