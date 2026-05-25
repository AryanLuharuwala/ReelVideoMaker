"""
Storyboard -> per-slide PNG via Playwright headless Chromium.
HTML template handles Mermaid (diagrams), KaTeX (math), highlight.js (code), Tailwind.
"""
import asyncio
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates"
WIDTH, HEIGHT = 1920, 1080


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html"]),
    )


def _render_html(slide: dict[str, Any], deck_title: str, idx: int, total: int) -> str:
    tpl = _env().get_template("slide.html.j2")
    return tpl.render(slide=slide, deck_title=deck_title, slide_index=idx, slide_count=total)


async def _render_slides_async(storyboard: dict[str, Any], out_dir: Path) -> list[Path]:
    from playwright.async_api import async_playwright

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = storyboard["slides"]
    deck_title = storyboard.get("title", "")
    pngs: list[Path] = []

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        ctx = await browser.new_context(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        for i, slide in enumerate(slides, start=1):
            html = _render_html(slide, deck_title, i, len(slides))
            html_path = out_dir / f"slide_{i:03d}.html"
            html_path.write_text(html)
            page = await ctx.new_page()
            await page.goto(html_path.as_uri())
            # Let Mermaid/KaTeX/highlight finish.
            await page.wait_for_load_state("networkidle")
            await page.wait_for_timeout(800)
            png_path = out_dir / f"slide_{i:03d}.png"
            await page.screenshot(path=str(png_path), full_page=False, omit_background=False)
            await page.close()
            pngs.append(png_path)
        await ctx.close()
        await browser.close()

    return pngs


def render_slides(storyboard: dict[str, Any], out_dir: Path) -> list[Path]:
    return asyncio.run(_render_slides_async(storyboard, out_dir))
