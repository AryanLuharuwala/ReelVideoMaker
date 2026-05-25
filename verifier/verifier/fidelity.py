"""
Fidelity check: for every slide in a grounded storyboard, score how well its
narration is supported by its cited chunks.

Method: cosine similarity between sentence embeddings (sentence-transformers).
For each narration sentence, find its highest-similarity cited chunk; aggregate.

No training needed — embedding model is off-the-shelf. Run before rendering to
catch hallucinations in the grounded output.

Score ranges 0–1. <0.4 means the narration drifted off the cited evidence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_model = None


def _embed_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _model


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in (s.strip() for s in parts) if len(p) > 3]


def _cosine(a, b) -> float:
    import numpy as np
    a = np.asarray(a); b = np.asarray(b)
    na = float((a * a).sum()) ** 0.5
    nb = float((b * b).sum()) ** 0.5
    if na == 0 or nb == 0: return 0.0
    return float((a * b).sum() / (na * nb))


@dataclass
class SlideFidelity:
    slide_index: int
    narration: str
    citations: list[str]
    per_sentence: list[tuple[str, str, float]]   # (sentence, best_chunk_id, sim)
    score: float                                  # mean per-sentence best sim


def fidelity_report(storyboard: dict[str, Any], chunks_by_id: dict[str, Any]) -> list[SlideFidelity]:
    """`chunks_by_id` maps chunk_id -> GroundingChunk (or any object with `.text`)."""
    m = _embed_model()
    out: list[SlideFidelity] = []
    for i, slide in enumerate(storyboard.get("slides", [])):
        narr = slide.get("narration", "")
        cites = slide.get("citations") or []
        chunk_texts = [chunks_by_id[c].text if hasattr(chunks_by_id[c], "text")
                       else chunks_by_id[c]["text"] for c in cites if c in chunks_by_id]
        if not chunk_texts or not narr.strip():
            out.append(SlideFidelity(i, narr, cites, [], 0.0))
            continue
        sents = _sentences(narr)
        if not sents:
            out.append(SlideFidelity(i, narr, cites, [], 0.0))
            continue
        s_emb = m.encode(sents, normalize_embeddings=True)
        c_emb = m.encode(chunk_texts, normalize_embeddings=True)
        per: list[tuple[str, str, float]] = []
        for j, s in enumerate(sents):
            best = max(range(len(c_emb)), key=lambda k: _cosine(s_emb[j], c_emb[k]))
            per.append((s, cites[best], _cosine(s_emb[j], c_emb[best])))
        score = sum(p[2] for p in per) / len(per)
        out.append(SlideFidelity(i, narr, cites, per, score))
    return out


def fidelity_score(storyboard: dict[str, Any], chunks_by_id: dict[str, Any]) -> float:
    rep = fidelity_report(storyboard, chunks_by_id)
    if not rep:
        return 0.0
    return sum(r.score for r in rep) / len(rep)
