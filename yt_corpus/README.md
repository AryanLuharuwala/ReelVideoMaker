# yt_corpus

Turn a pile of YouTube tutorial videos into a searchable, captioned corpus, then
let an LLM (or your own fine-tuned SLM) **remix** real clips into new tutorials —
all with one synthetic voice on top.

```
    YouTube ──┐
              │  yt-dlp (your fork)              ┌──── topic
              ▼                                  │
   per-video: video.mp4, audio.m4a, info.json    │
              │                                  ▼
              ▼ transcribe.py     ┌──────────────────────────────┐
   per-video: transcript.json     │   script_writer              │
              │                   │     - retrieves N candidates │
              ▼ keyframes.py      │     - LLM (Claude or SLM)    │
   per-video: scenes.json + PNGs  │     - outputs remix script   │
              │                   └──────────┬───────────────────┘
              ▼ vlm_caption.py               │
   per-video: scene_captions.json            ▼
              │                       compose.py
              ▼ index.py             - slices each clip
        out/corpus/corpus.json       - drops original audio
                                     - layers new TTS voice
                                     - concats all sections
                                              │
                                              ▼
                                       final tutorial.mp4
                                       (one voice, many sources)
```

## Install

```bash
cd yt_corpus
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

VLM captioning (`caption`) needs torch + transformers + Qwen2.5-VL weights, so run
that stage on the rtxserver inside the `omni` conda env. The other stages are CPU-fine.

ffmpeg must be on PATH (or `pip install imageio-ffmpeg`).

Env vars:

| var | when needed |
|-----|-------------|
| `ANTHROPIC_API_KEY` | `remix --backend claude` (or use Claude Code OAuth via `CLAUDE_CODE_OAUTH=1`) |
| `LOCAL_SLM_URL`, `LOCAL_SLM_MODEL` | `remix --backend local` |
| `TTS_BACKEND` | override TTS auto-pick: `kokoro` (default if installed) / `openai` / `silence` |
| `OPENAI_API_KEY` | only if you set `TTS_BACKEND=openai` |

**Whisper is local** (faster-whisper, CTranslate2). No OpenAI Whisper API.
**TTS defaults to Kokoro** (~80M-param local model). OpenAI TTS is an optional fallback.
**Claude is called via loom-provider-anthropic** so you can use either an API key
or your Claude Code OAuth session — set `CLAUDE_CODE_OAUTH=1` for the latter.

## End-to-end pipeline

```bash
# 1. Pull videos. URL can be one video, a channel, or a playlist.
python cli.py ingest "https://www.youtube.com/@3blue1brown" --root out/corpus --max 30

# 2. Transcripts (auto-uses YouTube captions when present, whisper otherwise)
python cli.py transcribe out/corpus

# 3. Scene-split + grab a representative frame per scene
python cli.py scenes out/corpus

# 4. (heavy, rtxserver) Label each frame with Qwen2.5-VL
python cli.py caption out/corpus

# 5. Aggregate everything into one searchable JSON
python cli.py index out/corpus

# 6. Generate a new tutorial: searches the corpus, lets the LLM write a script,
#    stitches clips, drops new TTS voiceover.
python cli.py remix "Why transformers use attention" --corpus out/corpus --out out/attention.mp4
```

## Why this works

- **Visuals stay real.** Every diagram, code block, animation, and equation comes
  from a hand-made tutorial. No diffusion text-rendering nonsense.
- **Voice stays consistent.** Source audio is dropped; one TTS voice carries
  the entire new video. No jarring channel-to-channel switches.
- **You can mix authors.** A diagram from one channel, a code walk-through from
  another, all narrated as if it were one teacher.
- **Length scales.** Want a 10-minute tutorial? The LLM picks 20 clips.

## Custom SLM (so we stop paying Claude for every remix)

The remix step calls an LLM with a TOPIC and ~24 retrieved CLIPS. That's a perfect
fit for a small model — there's no creative writing freedom, just "pick a subset
of these, write narration that matches each one". A 3B model post-fine-tune does
this on the 4090.

### Plan

1. **Bootstrap training data from Claude.**
   ```bash
   python -m yt_corpus.slm.prep_data \
       --corpus out/corpus \
       --topics examples/topics.txt \
       --out data/train.jsonl
   ```
   For each topic, this calls `write_script` with `backend=claude` and stores the
   `(system, user, assistant)` triple. Aim for **300–1000 rows**.

2. **LoRA fine-tune Qwen2.5-3B-Instruct.**
   ```bash
   pip install torch transformers accelerate peft bitsandbytes datasets trl
   python -m yt_corpus.slm.train_lora --data data/train.jsonl --out lora_out
   ```
   4-bit base + LoRA (r=16) fits comfortably in 24GB. Expect 2–6 hours for ~600 rows × 3 epochs.

3. **Serve over OpenAI-compatible API.** Either vLLM with hot-swappable LoRA
   adapters, or merge the LoRA and run llama.cpp. See `yt_corpus/slm/serve.py`.

4. **Switch the writer to local.**
   ```bash
   export LOCAL_SLM_URL=http://127.0.0.1:8080/v1
   export LOCAL_SLM_MODEL=tutorial-lora
   python cli.py remix "..." --backend local
   ```

### What the SLM learns

| Input | Output |
|-------|--------|
| topic + 24 candidate clips (transcripts + visual captions) | a strict-JSON script: 6–12 sections, each picking ONE candidate and writing 30-word narration that matches its visuals |

This is a constrained, structured task — way smaller than open-ended writing. A 3B LoRA is overkill in capability and perfect in cost.

## Folder layout

```
yt_corpus/
├── README.md
├── requirements.txt
├── cli.py                                # all stages exposed here
├── yt_corpus/
│   ├── ingest.py                         # yt-dlp wrapper
│   ├── transcribe.py                     # captions or faster-whisper
│   ├── keyframes.py                      # PySceneDetect + cv2
│   ├── vlm_caption.py                    # Qwen2.5-VL (rtxserver)
│   ├── index.py                          # corpus + BM25 search
│   ├── script_writer.py                  # topic+corpus -> remix script
│   ├── compose.py                        # script + TTS -> final mp4
│   └── slm/
│       ├── prep_data.py                  # bootstrap training set from Claude
│       ├── train_lora.py                 # 4-bit + LoRA Qwen2.5-3B
│       └── serve.py                      # vLLM / llama.cpp notes
├── examples/
│   └── topics.txt
└── out/                                  # everything generated lands here
    └── corpus/<video_id>/...
```

## On copyright

This pipeline downloads and re-mixes third-party copyrighted material. That's fine
for **personal study, research, or analysis**. **Do not** publish or monetize the
remixed videos without permission from the original creators. If you want commercial
output, replace the retrieval corpus with content you own or license.

## What's still hand-wavy

- The current retrieval is BM25 over transcript+caption. Plenty for ~1k clips.
  Past that, swap `index.py:Corpus.search` for a vector search (e.g. sentence-transformers + FAISS).
- The compositor stretches or loops source clips to match TTS duration. It works
  but can look unnatural at extreme ratios — write narrations whose duration is
  reasonably close to the source clip you've chosen.
- Whisper falls back to the `base` model. For better transcripts at the cost of
  speed, pass `--model small` or `medium` to the `transcribe` CLI.
