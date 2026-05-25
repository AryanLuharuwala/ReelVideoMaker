"""
End-to-end pipeline: topic (str) -> storyboard -> slides + narration -> mp4.

Usage:
    from tutorial_gen import generate
    generate(topic="React useEffect hook", out_dir="out/useEffect", voice="alloy")
"""
import json
from pathlib import Path
from typing import Any

from .storyboard import storyboard_for
from .grounded import grounded_storyboard_for
from .sources import fetch_sources
from .render_slides import render_slides
from .narrate import narrate_slides
from .compose import compose


def generate(
    *,
    topic: str | None = None,
    storyboard: dict[str, Any] | None = None,
    sources: list[str] | None = None,
    out_dir: str | Path = "out",
    voice: str = "alloy",
    fps: int = 30,
    llm_model: str = "claude-sonnet-4-6",
) -> Path:
    """Produce a tutorial mp4 from a topic.

    Three modes:
      - storyboard=...  : you provide the JSON, skip LLM entirely
      - topic + sources : GROUNDED mode (edit-only on fetched chunks)
      - topic only      : un-grounded mode (Claude writes from training data)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if storyboard is None:
        if not topic:
            raise ValueError("Provide either `topic` or `storyboard`.")
        if sources:
            chunks = fetch_sources(sources)
            (out_dir / "groundings.json").write_text(
                json.dumps([c.to_dict() for c in chunks], indent=2)
            )
            storyboard = grounded_storyboard_for(topic, chunks, model=llm_model)
        else:
            storyboard = storyboard_for(topic, model=llm_model)
        (out_dir / "storyboard.json").write_text(json.dumps(storyboard, indent=2))

    pngs = render_slides(storyboard, out_dir / "slides")
    audios = narrate_slides(storyboard, out_dir / "audio", voice=voice)
    return compose(pngs, audios, out_dir / "tutorial.mp4", fps=fps)
