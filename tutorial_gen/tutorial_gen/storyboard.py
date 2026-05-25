"""
Topic -> structured storyboard via Claude.

Storyboard schema (JSON):

{
  "title": "Understanding useEffect",
  "slides": [
    {"type":"title", "title":"useEffect", "subtitle":"Side effects in React",
     "narration":"This is a quick tour of the useEffect hook."},
    {"type":"bullets", "title":"Why useEffect?",
     "bullets":["Run code after render","Sync with external systems","Clean up on unmount"],
     "narration":"useEffect serves three main purposes ..."},
    {"type":"code", "title":"Basic syntax", "language":"javascript",
     "code":"useEffect(() => {\\n  console.log('mounted');\\n}, []);",
     "narration":"The simplest form takes a function and an empty deps array."},
    {"type":"math", "title":"Cleanup timing", "math":"t_{unmount} - t_{cleanup} = 0",
     "narration":"Cleanup runs exactly when the component unmounts."},
    {"type":"diagram", "title":"Lifecycle", "mermaid":"flowchart LR\\n  A[Render]-->B[Effect]\\n  B-->C[Cleanup]\\n  C-->A",
     "narration":"Visually, the cycle goes render -> effect -> cleanup -> render."}
  ]
}

Slide types: title | bullets | code | math | diagram | image
"""
import json
import os
import re
from typing import Any

# loom_anthropic is imported lazily inside storyboard_for() so re-rendering
# from a hand-written JSON works without it installed.

SYSTEM_PROMPT = """You are a tutorial scriptwriter. Given a topic, produce a STRICT JSON storyboard for a short educational video.

Rules:
- Output ONLY a JSON object. No markdown fences, no commentary.
- 6-12 slides total. Each slide must be tightly focused.
- Use a variety of slide types: title (always first), bullets, code, math, diagram. Reserve 'image' only when the caller will provide a path.
- 'narration' is the spoken voice-over for that slide. Write it conversationally, 20-50 words per slide. Do NOT include slide titles or 'in this slide' meta-commentary.
- For 'code': use real, runnable, idiomatic code with proper escapes (\\n for newlines inside JSON strings).
- For 'math': KaTeX LaTeX, no $ delimiters (we add them).
- For 'diagram': valid Mermaid 11 syntax (flowchart, sequenceDiagram, etc).
- 'bullets': 3-5 short items, no trailing punctuation.
- The last slide should summarize and prompt next action.

Schema:
{
  "title": str,
  "slides": [ {"type": "title"|"bullets"|"code"|"math"|"diagram",
               "title"?: str, "subtitle"?: str, "bullets"?: [str], "code"?: str, "language"?: str,
               "math"?: str, "note"?: str, "mermaid"?: str,
               "narration": str } ]
}"""


def storyboard_for(topic: str, *, model: str = "claude-sonnet-4-6", use_oauth: bool | None = None) -> dict[str, Any]:
    """Generate a storyboard JSON for the given topic.

    Uses loom_anthropic.AnthropicProvider. Auth:
      - if env has CLAUDE_CODE_OAUTH_TOKEN or the loom OAuth proxy is configured,
        call oauth.enable() once (set use_oauth=True to force it)
      - else falls through to ANTHROPIC_API_KEY
    """
    from loom_anthropic import AnthropicProvider, oauth
    from .trace import log_call

    if use_oauth is None:
        use_oauth = bool(os.environ.get("CLAUDE_CODE_OAUTH") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
    if use_oauth:
        oauth.enable()
    user_msg = f"Topic: {topic}\n\nProduce the storyboard JSON now."
    provider = AnthropicProvider(model=model)
    resp = provider.complete(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=4000,
    )
    text = (resp.text or "").strip()
    log_call(task="tutorial_storyboard", system=SYSTEM_PROMPT, user=user_msg,
             assistant=text, model=model, extra={"topic": topic})
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)
