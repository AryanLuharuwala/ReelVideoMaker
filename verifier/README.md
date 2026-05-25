# verifier

Two complementary scorers for the tutorial generator.

| | What it checks | Trained? |
|---|---|---|
| **fidelity** | Does the grounded storyboard's narration actually trace back to its cited chunks? | No — uses off-the-shelf sentence-transformers |
| **preference** | Would a viewer like this storyboard? | Yes — small MLP head; trained on YouTube comments + user thumbs |

## fidelity

Catches Claude hallucinations in `--source ...` (grounded) mode by comparing
each narration sentence against the cited chunks.

```python
from verifier import fidelity_score, fidelity_report
score = fidelity_score(storyboard, chunks_by_id)        # 0..1
detail = fidelity_report(storyboard, chunks_by_id)      # per-slide breakdown
```

Use in the pipeline:

```python
from tutorial_gen.sources import fetch_sources
chunks = fetch_sources(["arxiv:2301.12345", "yt:abc"])
storyboard = grounded_storyboard_for(topic, chunks)
score = fidelity_score(storyboard, {c.chunk_id: c for c in chunks})
if score < 0.5:
    raise RuntimeError(f"narration drifted from citations (score={score:.2f})")
```

## preference

A 2-layer MLP on top of sentence-transformer embeddings, scoring `(topic, storyboard) → [0,1]`.

### Training plan

The model needs preference data. We get it from three sources:

**1. YouTube comment sentiment (warm start, no manual labelling)**

For each source video we've ingested, we already have:
- `scenes.json` (time-bracketed scenes)
- `comments.json` (after running `yt_corpus cli.py comments`)

Comments with timestamp markers like "1:23" get attributed to the matching scene.
Likes weight the contribution. Like-weighted sentiment per scene → soft label.

```bash
# scrape comments per video
python yt_corpus/cli.py comments yt_corpus/out/corpus

# turn them into preference rows
python -m verifier.prep_comments \
    --corpus yt_corpus/out/corpus \
    --out verifier/data/pref_yt.jsonl
```

**2. User thumbs (hard signal, collected over time)**

Hook the existing web app: add `POST /api/feedback {job_id, thumb: "up"|"down"}`,
write rows to `data/pref_user.jsonl`. Score: 1.0 for up, 0.0 for down.

```jsonl
{"topic":"Closures in JS","storyboard_text":"...","label":1.0,"source":"user_thumb"}
```

**3. DPO pairs (cheap, opinionated)**

Re-render the same topic twice with different LLM temperatures / models / sources.
Click which one is better. Pairs go straight into Bradley-Terry training.

### Train

```bash
python -m verifier.train \
    --data data/pref_yt.jsonl data/pref_user.jsonl data/pref_dpo.jsonl \
    --out pref_head.pt
```

Output is a small `pref_head.pt` (only the MLP — backbone loaded fresh each time).

### Use

```python
from verifier import PreferenceModel
pm = PreferenceModel(head_path="pref_head.pt")
score = pm.score(topic="React useEffect", storyboard=storyboard_dict)
# Optionally regenerate if too low
```

## Wiring it into the generator

Two hooks:

1. **Before rendering** (cheap; rejects bad outputs):
   ```python
   sb = grounded_storyboard_for(topic, chunks)
   if fidelity_score(sb, {c.chunk_id: c for c in chunks}) < 0.5: ...
   if PreferenceModel("pref_head.pt").score(topic, sb) < 0.4: ...
   ```

2. **Best-of-N selection** (when you can afford multiple LLM calls):
   Generate N storyboards with different seeds → score each → pick the best.

## Files

```
verifier/
├── README.md
├── verifier/
│   ├── fidelity.py        # citations ↔ narration similarity, no training
│   ├── preference.py      # PreferenceModel: backbone + MLP head
│   ├── prep_comments.py   # yt comments → preference rows
│   └── train.py           # SFT-style training on aggregated rows
└── data/                  # JSONL preference rows
```

## Notes

- VADER sentiment in `prep_comments.py` is a placeholder lexicon. For better signal,
  swap to `vaderSentiment` (pip install) or a small classifier model.
- Sentence-transformer model is `all-MiniLM-L6-v2` (22M params, 384-d). Bumping
  to `BAAI/bge-base-en-v1.5` (~110M, 768-d) buys a noticeable quality jump.
- DPO pairs are the highest-signal data per labelling minute. If you can stand up
  a "which is better A/B?" UI in the web app, do that first.
