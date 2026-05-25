"""
Pluggable source fetchers. Each fetcher returns a list of GroundingChunk objects:
short, citeable snippets that the grounded editor will turn into slide narration.

A "source spec" string identifies what to fetch:
  arxiv:2301.12345
  url:https://docs.python.org/3/tutorial/datastructures.html#list-comprehensions
  yt:dQw4w9WgXcQ           (must already be ingested into yt_corpus/out/corpus)
  text:/path/to/file.txt   (any plain text/markdown file you have locally)

Use:
    from tutorial_gen.sources import fetch_sources
    chunks = fetch_sources(["arxiv:2301.12345", "url:https://..."])

Adding a new source = drop a new module here that exposes `fetch(spec) -> [GroundingChunk]`
and register it in the SCHEMES dict below.
"""
from dataclasses import dataclass, asdict
from typing import Callable


@dataclass
class GroundingChunk:
    chunk_id: str          # short, stable id we'll cite e.g. "arxiv:2301.12345#sec2.1"
    source_kind: str       # "arxiv" | "url" | "youtube" | "text"
    source_id: str         # paper id / URL / video id / file path
    title: str             # short human label for footnote
    text: str              # the actual citeable text (1 paragraph or one section)
    metadata: dict | None = None

    def to_prompt_block(self) -> str:
        head = f"[{self.chunk_id}] {self.title}"
        return f"{head}\n{self.text.strip()}\n"

    def to_dict(self) -> dict:
        return asdict(self)


from .arxiv import fetch as _fetch_arxiv  # noqa: E402
from .webdoc import fetch as _fetch_webdoc  # noqa: E402
from .youtube import fetch as _fetch_youtube  # noqa: E402
from .text import fetch as _fetch_text  # noqa: E402

SCHEMES: dict[str, Callable[[str], list[GroundingChunk]]] = {
    "arxiv": _fetch_arxiv,
    "url":   _fetch_webdoc,
    "yt":    _fetch_youtube,
    "text":  _fetch_text,
}


def fetch_sources(specs: list[str]) -> list[GroundingChunk]:
    """Resolve a list of source spec strings into a flat list of grounding chunks."""
    out: list[GroundingChunk] = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"bad source spec {spec!r}; expected scheme:value")
        scheme, value = spec.split(":", 1)
        fn = SCHEMES.get(scheme)
        if fn is None:
            raise ValueError(f"unknown source scheme {scheme!r}; known: {list(SCHEMES)}")
        out.extend(fn(value))
    return out


__all__ = ["GroundingChunk", "fetch_sources", "SCHEMES"]
