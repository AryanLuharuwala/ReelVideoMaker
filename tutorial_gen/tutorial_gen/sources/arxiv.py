"""
Fetch an arxiv paper and split it into citeable section chunks.

We grab the arxiv abstract page (HTML) and the PDF text. PDFs go through
pdfminer.six for extraction. We chunk on visible section headings if available;
otherwise we fall back to paragraph chunks of ~1500 chars each.
"""
from __future__ import annotations

import os
import re
from typing import Iterable

import httpx


def fetch(arxiv_id: str) -> list:
    """spec: 'arxiv:2301.12345' -> arxiv_id == '2301.12345'."""
    from . import GroundingChunk

    abs_url = f"https://arxiv.org/abs/{arxiv_id}"
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    # Title + abstract from the HTML page (lightweight scrape — no extra deps).
    title, abstract = _abs_page(abs_url)
    chunks: list[GroundingChunk] = [
        GroundingChunk(
            chunk_id=f"arxiv:{arxiv_id}#abs",
            source_kind="arxiv",
            source_id=arxiv_id,
            title=f"{title} — Abstract",
            text=abstract,
            metadata={"url": abs_url},
        ),
    ]

    # Full text from the PDF.
    try:
        pdf_bytes = httpx.get(pdf_url, follow_redirects=True, timeout=60).content
        body_text = _pdf_to_text(pdf_bytes)
        for i, (section_label, section_text) in enumerate(_split_sections(body_text)):
            chunks.append(GroundingChunk(
                chunk_id=f"arxiv:{arxiv_id}#sec{i+1}",
                source_kind="arxiv",
                source_id=arxiv_id,
                title=f"{title} — {section_label}",
                text=section_text,
                metadata={"url": pdf_url, "section": section_label},
            ))
    except Exception as e:
        # PDF parsing is optional — abstract alone is still useful.
        print(f"[arxiv] PDF extraction failed for {arxiv_id}: {e}")

    return chunks


def _abs_page(url: str) -> tuple[str, str]:
    html = httpx.get(url, follow_redirects=True, timeout=30).text
    title = _meta(html, "og:title") or _between(html, "<title>", "</title>") or ""
    title = re.sub(r"\s*\[\d+\.\d+\]\s*", "", title).strip()
    abstract = _between(html, '<blockquote class="abstract mathjax">', "</blockquote>") or ""
    abstract = re.sub(r"<[^>]+>", "", abstract).strip()
    abstract = re.sub(r"\s+", " ", abstract).replace("Abstract: ", "", 1)
    return title, abstract


def _meta(html: str, prop: str) -> str | None:
    m = re.search(rf'<meta[^>]+property="{prop}"[^>]+content="([^"]+)"', html)
    return m.group(1) if m else None


def _between(html: str, start: str, end: str) -> str | None:
    a = html.find(start)
    if a < 0:
        return None
    b = html.find(end, a + len(start))
    if b < 0:
        return None
    return html[a + len(start):b]


def _pdf_to_text(pdf_bytes: bytes) -> str:
    # Lazy import so plain `arxiv:` failures don't crash on import.
    from pdfminer.high_level import extract_text
    from io import BytesIO
    return extract_text(BytesIO(pdf_bytes))


_SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+)*\s+[A-Z][^\n]{2,80})\s*$", re.MULTILINE)


def _split_sections(text: str) -> Iterable[tuple[str, str]]:
    # Try to split on numbered headings like "1 Introduction" / "2.1 Method".
    headings = list(_SECTION_RE.finditer(text))
    if len(headings) >= 3:
        for i, m in enumerate(headings):
            label = m.group(1).strip()
            start = m.end()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
            body = text[start:end].strip()
            body = re.sub(r"\s+\n", "\n", body)
            body = re.sub(r"\n{3,}", "\n\n", body)
            if body:
                # Further chunk overly long sections.
                for j, piece in enumerate(_chunk_paragraphs(body, target=1500)):
                    suffix = "" if j == 0 else f" (part {j+1})"
                    yield (label + suffix, piece)
        return

    # Fallback: paragraph chunks of ~1500 chars.
    for j, piece in enumerate(_chunk_paragraphs(text, target=1500), start=1):
        yield (f"para-{j}", piece)


def _chunk_paragraphs(text: str, target: int = 1500) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    cur = 0
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if cur + len(para) > target and buf:
            parts.append("\n\n".join(buf))
            buf, cur = [], 0
        buf.append(para)
        cur += len(para) + 2
    if buf:
        parts.append("\n\n".join(buf))
    return parts
