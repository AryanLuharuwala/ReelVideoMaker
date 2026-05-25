"""
Preference verifier: scores a storyboard for "would a user like this".

Architecture (small):
  Input  : embed(topic) + embed(storyboard text) -> 768d concat
  Hidden : 1 MLP block
  Output : scalar reward in [0, 1]

Trained on three sources of preference signal:

A) YouTube comment sentiment, anchored to source clips
   - For each source clip used in a storyboard, look up its scene's comments
     (yt_corpus/<vid>/comments.json plus comment timestamps)
   - Aggregate like-weighted sentiment as a soft label per chunk

B) User thumbs up/down on generated tutorials (from the web app)
   - Each thumb-up storyboard gets reward >0.7, thumb-down <0.3

C) DPO-style pairs (preferred, dispreferred) on the same topic
   - Bradley-Terry loss on pairs

Inference: load the trained MLP, embed (topic, storyboard_summary), get a scalar.
Reject or regenerate if score < threshold.

This module exposes the model + a stub `train(...)` function. Real training
happens once enough preference data accumulates — see README for the plan.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PreferenceExample:
    topic: str
    storyboard_text: str         # flattened narration for embedding
    label: float                 # in [0, 1] for absolute; for pairs use 1.0/0.0 sides
    source: str                  # "yt_comments" | "user_thumb" | "dpo_pair"
    extra: dict | None = None


def storyboard_to_text(storyboard: dict) -> str:
    """Flatten a storyboard into a single string for embedding."""
    bits = [storyboard.get("title", "")]
    for s in storyboard.get("slides", []):
        bits.append(s.get("title", "") or "")
        bits.append(s.get("narration", "") or "")
    return "\n".join(b for b in bits if b).strip()


class PreferenceModel:
    """Tiny MLP head on top of sentence-transformer embeddings.

    The model file (`pref_head.pt`) is a state_dict for the MLP only — the
    embedding backbone is loaded fresh each time.
    """

    def __init__(self, head_path: str | Path | None = None, device: str = "auto"):
        import torch
        from sentence_transformers import SentenceTransformer

        self.backbone = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        dim = self.backbone.get_sentence_embedding_dimension()
        self.head = torch.nn.Sequential(
            torch.nn.Linear(dim * 2, 256),
            torch.nn.GELU(),
            torch.nn.Linear(256, 1),
            torch.nn.Sigmoid(),
        )
        if head_path and Path(head_path).exists():
            self.head.load_state_dict(torch.load(head_path, map_location="cpu"))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.head.to(self.device)
        self.head.eval()

    def score(self, topic: str, storyboard: dict) -> float:
        import torch
        text = storyboard_to_text(storyboard)
        e_topic = self.backbone.encode([topic], normalize_embeddings=True)
        e_sb = self.backbone.encode([text], normalize_embeddings=True)
        x = torch.cat([torch.tensor(e_topic), torch.tensor(e_sb)], dim=-1).to(self.device)
        with torch.no_grad():
            return float(self.head(x).item())


def load_jsonl(path: str | Path) -> list[PreferenceExample]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        d = json.loads(line)
        rows.append(PreferenceExample(**d))
    return rows
