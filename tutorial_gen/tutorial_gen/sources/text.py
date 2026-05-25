"""
Local plain-text or markdown file as a grounding source.

spec: 'text:/path/to/notes.md'
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def fetch(path_str: str) -> list:
    from . import GroundingChunk
    from .webdoc import _paragraph_chunks

    p = Path(path_str).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    text = p.read_text(errors="ignore")
    base = hashlib.sha1(str(p).encode()).hexdigest()[:8]
    title = p.stem
    chunks = []
    for i, piece in enumerate(_paragraph_chunks(text, target=1500), start=1):
        chunks.append(GroundingChunk(
            chunk_id=f"text:{base}#p{i}",
            source_kind="text",
            source_id=str(p),
            title=title,
            text=piece,
            metadata={"path": str(p)},
        ))
    return chunks
