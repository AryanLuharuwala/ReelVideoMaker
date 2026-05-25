# tutorial_gen

Turn a topic into a narrated tutorial mp4. Slides are real HTML (Tailwind +
KaTeX + Mermaid + highlight.js), so text, math, code, and diagrams render
sharply — not as fuzzy diffusion guesses.

```
topic
  └── Claude → storyboard.json
        ├── Playwright (Chromium) → slide_NNN.png (1920x1080)
        ├── OpenAI TTS → slide_NNN.mp3
        └── ffmpeg → tutorial.mp4   ← final
```

## Install

```bash
cd tutorial_gen
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium             # one-time, ~150MB
# ffmpeg must be on PATH (or `pip install imageio-ffmpeg` as a fallback)
```

Environment variables:

| var | used for |
|-----|----------|
| `ANTHROPIC_API_KEY` | storyboard generation (Claude via loom-provider-anthropic) |
| `CLAUDE_CODE_OAUTH=1` | use Claude Code OAuth session instead of API key |
| `TTS_BACKEND` | `kokoro` (default if installed) · `openai` · `silence` |
| `OPENAI_API_KEY` | only if `TTS_BACKEND=openai` |

TTS defaults to **Kokoro** — a ~80M-param model that runs locally with no API.
If you don't want Kokoro installed, set `TTS_BACKEND=silence` and the pipeline
falls back to silent placeholder audio so you can iterate on visuals without
ever calling an external service.

## CLI

```bash
# topic → final mp4 (un-grounded; Claude writes from training data)
python cli.py --topic "Understanding useEffect in React" --out out/useEffect

# GROUNDED: Claude can only edit chunks fetched from your sources
python cli.py --topic "Attention is all you need, in 5 minutes" \
    --source arxiv:1706.03762 \
    --source url:https://jalammar.github.io/illustrated-transformer/ \
    --out out/attention

# Mix YouTube transcripts as sources (must be ingested via yt_corpus first)
python cli.py --topic "Backpropagation, intuitively" \
    --source yt:Ilg3gGewQ5U \
    --source text:./my_notes.md \
    --out out/bp

# re-render from a hand-edited storyboard (skip the LLM call)
python cli.py --storyboard out/useEffect/storyboard.json --out out/useEffect

# pick a voice
python cli.py --topic "Big-O notation" --voice nova --out out/big-o
```

### Source schemes

| scheme | example | what it fetches |
|--------|---------|-----------------|
| `arxiv:` | `arxiv:1706.03762` | abstract + PDF sections from arxiv.org |
| `url:`   | `url:https://docs.python.org/...` | main readable content of a web page |
| `yt:`    | `yt:VIDEO_ID` | transcript + scene visual captions (must be pre-ingested with yt_corpus) |
| `text:`  | `text:./notes.md` | any local text or markdown file |

When `--source` is given, Claude runs in **edit-only mode**: every slide must
include a `citations` array referencing the chunk_ids it drew from. Slides
without citations are rejected. See `tutorial_gen/grounded.py` for the
constraint prompt and `verifier/` for fidelity checking.

Outputs in `out/<name>/`:
- `storyboard.json`  the structured plan; edit and re-run to iterate
- `slides/slide_NNN.png` and `.html`
- `audio/slide_NNN.mp3`
- `tutorial.mp4`  ← final

## Python API

```python
from tutorial_gen import generate

mp4 = generate(topic="Closures in JavaScript", out_dir="out/closures")

# or skip the LLM:
import json
sb = json.load(open("examples/storyboard_example.json"))
mp4 = generate(storyboard=sb, out_dir="out/useEffect")
```

## Storyboard schema

```jsonc
{
  "title": "...",
  "slides": [
    { "type": "title",   "title": "...", "subtitle": "...", "narration": "..." },
    { "type": "bullets", "title": "...", "bullets": ["..."],            "narration": "..." },
    { "type": "code",    "title": "...", "code": "...", "language": "python", "narration": "..." },
    { "type": "math",    "title": "...", "math": "\\int_0^1 x \\,dx",        "narration": "..." },
    { "type": "diagram", "title": "...", "mermaid": "flowchart LR\\nA-->B",  "narration": "..." },
    { "type": "image",   "image_path": "/abs/path.png", "narration": "..." }
  ]
}
```

Each slide is on screen for exactly the duration of its narration mp3 — no fixed timing.

## Folder layout

```
tutorial_gen/
├── README.md
├── requirements.txt
├── cli.py                 # argparse front-end
├── templates/
│   └── slide.html.j2      # the rendered HTML; tweak styling here
├── tutorial_gen/          # importable Python package
│   ├── pipeline.py        # generate(topic=...) entry point
│   ├── storyboard.py      # Claude → storyboard JSON
│   ├── render_slides.py   # storyboard JSON → PNGs
│   ├── narrate.py         # storyboard JSON → MP3s (OpenAI TTS)
│   └── compose.py         # PNGs + MP3s → MP4
├── examples/
│   └── storyboard_example.json
└── out/                   # generated artifacts go here
```

## Plugging into the existing web app

Later, from anywhere on the rtxserver:

```python
import sys; sys.path.insert(0, "/path/to/tutorial_gen")
from tutorial_gen import generate
generate(topic="...", out_dir="...")
```

If you want LTX b-roll between slides, generate LTX clips separately and add `{"type":"image","image_path":...}` slides — or extend the schema with a `video` slide type and concat the videos in `compose.py`.

## Notes / gotchas

- Slides are rendered at 1920×1080 by default. Change in `render_slides.py:WIDTH/HEIGHT`.
- Mermaid and KaTeX need ~800ms after `networkidle` to finish. Bump the `wait_for_timeout` if your diagrams are heavy.
- `slide.html.j2` uses CDNs for Tailwind/KaTeX/highlight/Mermaid — works offline only if you pre-bundle.
- If `OPENAI_API_KEY` is not set, narration falls back to 2 seconds of silence per slide so the pipeline still produces a video (handy for fast iteration on visuals).
