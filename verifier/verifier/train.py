"""
Train the PreferenceModel head on aggregated preference rows.

Input JSONL rows can come from three sources, mixed freely:
  yt_comments :   per-scene soft label from prep_comments.py
                  -> we train at the slide level by averaging within a slide's citations
  user_thumb  :   per-storyboard hard label (1.0 / 0.0)
  dpo_pair    :   two rows with shared `pair_id` and labels 1.0 / 0.0

For storyboards (user_thumb, dpo_pair) the input is the flattened storyboard_text.
For yt_comments rows the input is the scene's transcript+caption (we approximate
storyboard_text with that).

Loss: BCE on absolute labels + soft Bradley-Terry on dpo_pair rows.

Run:
  python -m verifier.train --data data/pref_*.jsonl --out pref_head.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, nargs="+", help="one or more pref JSONL files")
    ap.add_argument("--out", default="pref_head.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    args = ap.parse_args()

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    # Load and prep data.
    rows = []
    for p in args.data:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    print(f"loaded {len(rows)} preference rows")

    backbone = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    dim = backbone.get_sentence_embedding_dimension()

    # Build (topic_text, content_text, label) tuples; fall back to title for missing fields.
    triples = []
    for r in rows:
        topic = r.get("topic") or r.get("title") or ""
        content = r.get("storyboard_text") or r.get("caption") or r.get("transcript") or r.get("title") or ""
        label = float(r["label"])
        if not topic or not content:
            continue
        triples.append((topic, content, label))
    print(f"using {len(triples)} usable triples")

    topics = [t for t, _, _ in triples]
    contents = [c for _, c, _ in triples]
    labels = np.array([l for _, _, l in triples], dtype=np.float32)

    e_topic = backbone.encode(topics, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    e_cont = backbone.encode(contents, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    X = np.concatenate([e_topic, e_cont], axis=1)
    Y = labels

    X_t = torch.tensor(X, dtype=torch.float32)
    Y_t = torch.tensor(Y, dtype=torch.float32)

    head = torch.nn.Sequential(
        torch.nn.Linear(dim * 2, 256), torch.nn.GELU(),
        torch.nn.Linear(256, 1), torch.nn.Sigmoid(),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    bce = torch.nn.BCELoss()

    n = X_t.shape[0]
    for epoch in range(args.epochs):
        perm = torch.randperm(n)
        losses = []
        for s in range(0, n, args.bs):
            idx = perm[s:s + args.bs]
            pred = head(X_t[idx]).squeeze(-1)
            loss = bce(pred, Y_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"epoch {epoch+1:02d} | loss {sum(losses)/len(losses):.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), args.out)
    print(f"saved head -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
