"""
Fetch a web page, extract the readable main content, split into paragraph chunks.

Uses `readability-lxml` if available (best quality); falls back to a naive
"strip tags" pass that still produces usable chunks for most docs sites.
"""
from __future__ import annotations

import hashlib
import re

import httpx


def fetch(url: str) -> list:
    from . import GroundingChunk

    html = httpx.get(url, follow_redirects=True, timeout=30,
                     headers={"User-Agent": "tutorial_gen/1.0"}).text

    title, body = _extract(html, url)
    base = hashlib.sha1(url.encode()).hexdigest()[:8]
    chunks = []
    for i, piece in enumerate(_paragraph_chunks(body, target=1200), start=1):
        chunks.append(GroundingChunk(
            chunk_id=f"url:{base}#p{i}",
            source_kind="url",
            source_id=url,
            title=title or url,
            text=piece,
            metadata={"url": url, "para": i},
        ))
    return chunks


def _extract(html: str, url: str) -> tuple[str, str]:
    title = ""
    body = html
    # Prefer readability if installed.
    try:
        from readability import Document  # type: ignore
        doc = Document(html)
        title = doc.short_title() or ""
        body_html = doc.summary(html_partial=True)
        body = _strip_tags(body_html)
    except Exception:
        # Naive fallback.
        m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        if m:
            title = re.sub(r"\s+", " ", m.group(1)).strip()
        body = _strip_tags(html)
    return title, body


def _strip_tags(html: str) -> str:
    # Remove script/style blocks entirely.
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.I | re.S)
    # Replace block elements with newlines.
    html = re.sub(r"</?(?:p|div|section|article|li|h[1-6]|br|tr)[^>]*>", "\n", html, flags=re.I)
    # Strip the rest.
    text = re.sub(r"<[^>]+>", "", html)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _paragraph_chunks(text: str, target: int = 1200) -> list[str]:
    out, buf, cur = [], [], 0
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if cur + len(para) > target and buf:
            out.append("\n\n".join(buf))
            buf, cur = [], 0
        buf.append(para)
        cur += len(para) + 2
    if buf:
        out.append("\n\n".join(buf))
    return out
