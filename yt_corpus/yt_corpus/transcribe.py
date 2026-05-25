"""
Transcript extraction. **Fully local** — no OpenAI Whisper API call.

Strategy:
  1. If <vdir>/captions.en.vtt exists, parse it (already-authored YouTube captions).
  2. Else, run local Whisper via `faster-whisper` (CTranslate2 backend, GPU or CPU).

Output (always written): <vdir>/transcript.json
  {
    "source": "yt_caption" | "whisper",
    "language": "en",
    "segments": [
      {"start": 0.0, "end": 3.4, "text": "Hello and welcome..."},
      ...
    ]
  }
"""
import json
import re
from pathlib import Path


def _parse_vtt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    # VTT lines like "00:00:01.000 --> 00:00:03.400"
    segs: list[dict] = []
    cur_start = cur_end = None
    cur_text: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if "-->" in line:
            if cur_start is not None and cur_text:
                segs.append({"start": cur_start, "end": cur_end, "text": " ".join(cur_text).strip()})
            cur_text = []
            try:
                a, b = [x.strip().split(" ")[0] for x in line.split("-->")]
                cur_start, cur_end = _vtt_ts(a), _vtt_ts(b)
            except Exception:
                cur_start = cur_end = None
        elif line and not line.startswith(("WEBVTT", "NOTE", "Kind:", "Language:")):
            # Strip inline tag noise from auto-captions: <c>, <00:00:01.000>
            clean = re.sub(r"<[^>]+>", "", line)
            if clean.strip():
                cur_text.append(clean.strip())
    if cur_start is not None and cur_text:
        segs.append({"start": cur_start, "end": cur_end, "text": " ".join(cur_text).strip()})
    # dedupe consecutive identical lines (common in auto-captions)
    out, last = [], None
    for s in segs:
        if s["text"] != last:
            out.append(s)
            last = s["text"]
    return out


def _vtt_ts(s: str) -> float:
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def _whisper(audio_path: Path, *, model: str = "base", language: str = "en") -> list[dict]:
    from faster_whisper import WhisperModel
    wm = WhisperModel(model, device="auto", compute_type="auto")
    segs_iter, _info = wm.transcribe(str(audio_path), language=language, vad_filter=True)
    return [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()} for s in segs_iter]


def transcribe(vdir: str | Path, *, prefer_captions: bool = True, whisper_model: str = "base") -> dict:
    vdir = Path(vdir)
    caps = vdir / "captions.en.vtt"
    if prefer_captions and caps.exists():
        segs = _parse_vtt(caps)
        out = {"source": "yt_caption", "language": "en", "segments": segs}
    else:
        audio = vdir / "audio.m4a"
        if not audio.exists():
            raise FileNotFoundError(f"no audio at {audio}")
        segs = _whisper(audio, model=whisper_model)
        out = {"source": "whisper", "language": "en", "segments": segs}
    (vdir / "transcript.json").write_text(json.dumps(out, indent=2))
    return out
