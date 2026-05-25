"""
Aggregate per-video artifacts into one searchable corpus.

Each entry is a "clip" = (video_id, scene_id, time-range, transcript text covering it,
visual caption). Search is just BM25-style scoring over transcript+caption — plenty
for a small corpus. Swap in a vector index later if you grow past ~10k clips.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", s.lower())


def _transcript_for_range(transcript: dict, a: float, b: float) -> str:
    parts = []
    for seg in transcript.get("segments", []):
        if seg["end"] >= a and seg["start"] <= b:
            parts.append(seg["text"])
    return " ".join(parts).strip()


def build_corpus(root: str | Path) -> "Corpus":
    root = Path(root)
    clips: list[dict] = []
    for vdir in sorted(p for p in root.iterdir() if p.is_dir()):
        info_p = vdir / "info.json"
        trans_p = vdir / "transcript.json"
        scenes_p = vdir / "scenes.json"
        if not (info_p.exists() and trans_p.exists() and scenes_p.exists()):
            continue
        info = json.loads(info_p.read_text())
        trans = json.loads(trans_p.read_text())
        scenes = json.loads(scenes_p.read_text())
        caps_p = vdir / "scene_captions.json"
        caps = {c["id"]: c for c in json.loads(caps_p.read_text())} if caps_p.exists() else {}

        for sc in scenes:
            cap = caps.get(sc["id"], {})
            clips.append({
                "video_id": vdir.name,
                "video_title": info.get("title"),
                "channel": info.get("uploader"),
                "duration": info.get("duration"),
                "url": info.get("webpage_url"),
                "scene_id": sc["id"],
                "start": sc["start"], "end": sc["end"],
                "video_path": str(vdir / "video.mp4"),
                "frame_path": str(vdir / "keyframes" / sc["frame"]),
                "transcript": _transcript_for_range(trans, sc["start"], sc["end"]),
                "visual_kind": cap.get("visual_kind", ""),
                "visual_caption": cap.get("caption", ""),
                "visual_ocr": cap.get("ocr", ""),
            })
    corpus = Corpus(clips=clips)
    (root / "corpus.json").write_text(json.dumps(clips, indent=2))
    return corpus


class Corpus:
    def __init__(self, clips: list[dict]):
        self.clips = clips
        # Pre-tokenize for fast BM25-ish ranking.
        self._docs = [
            (i, _tokens(c["transcript"]) + _tokens(c["visual_caption"]) + _tokens(c["visual_ocr"]))
            for i, c in enumerate(clips)
        ]
        self._df = Counter()
        for _, toks in self._docs:
            for t in set(toks):
                self._df[t] += 1
        self._N = max(1, len(self._docs))

    @classmethod
    def load(cls, path: str | Path) -> "Corpus":
        return cls(clips=json.loads(Path(path).read_text()))

    def search(self, query: str, *, k: int = 8) -> list[tuple[float, dict]]:
        q = _tokens(query)
        scores = []
        for i, toks in self._docs:
            if not toks:
                continue
            tf = Counter(toks)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (self._N - self._df[term] + 0.5) / (self._df[term] + 0.5))
                s += idf * (tf[term] / (tf[term] + 1.5))
            if s > 0:
                scores.append((s, self.clips[i]))
        scores.sort(key=lambda x: -x[0])
        return scores[:k]
