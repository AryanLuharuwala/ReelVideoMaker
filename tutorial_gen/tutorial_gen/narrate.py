"""
Storyboard narration text -> per-slide audio file.

Backends (auto-pick, prefer local):
  - kokoro       : local Kokoro-82M TTS (`pip install kokoro soundfile`)
                   no API key; runs on CPU/GPU; high quality
  - openai       : OpenAI TTS API (only if OPENAI_API_KEY set AND kokoro missing)
  - silence      : 2s silent WAV per slide (final fallback for offline iteration)

Override the auto-pick via env var:
  TTS_BACKEND=kokoro|openai|silence
"""
import contextlib
import os
import wave
from pathlib import Path
from typing import Any


def _detect_backend() -> str:
    forced = os.environ.get("TTS_BACKEND", "").lower()
    if forced:
        return forced
    try:
        import kokoro  # noqa: F401
        return "kokoro"
    except Exception:
        pass
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "silence"


# Map OpenAI voice names to a reasonable Kokoro equivalent so the same CLI
# invocation works against either backend.
_OAI_TO_KOKORO = {
    "alloy":   "af_heart",
    "nova":    "af_bella",
    "shimmer": "af_nicole",
    "echo":    "am_michael",
    "fable":   "am_adam",
    "onyx":    "am_eric",
}

_kokoro_pipeline = None


def _kokoro(text: str, out_path: Path, *, voice: str = "af_heart") -> None:
    """Kokoro-82M, runs locally. Default voice 'af_heart' (warm, neutral)."""
    global _kokoro_pipeline
    if _kokoro_pipeline is None:
        from kokoro import KPipeline
        _kokoro_pipeline = KPipeline(lang_code="a")  # 'a' = American English
    import numpy as np
    import soundfile as sf

    audio_chunks = []
    for _gs, _ps, audio in _kokoro_pipeline(text, voice=voice):
        audio_chunks.append(np.asarray(audio))
    if not audio_chunks:
        _silent_wav(out_path, 2.0)
        return
    full = np.concatenate(audio_chunks)
    # Kokoro outputs 24kHz mono float32 in [-1, 1]
    wav_path = out_path.with_suffix(".wav")
    sf.write(str(wav_path), full, 24000)


def _openai(text: str, out_path: Path, *, voice: str = "alloy", model: str = "tts-1") -> None:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    resp = client.audio.speech.create(model=model, voice=voice, input=text, response_format="mp3")
    out_path.write_bytes(resp.read())


def _silent_wav(out_path: Path, seconds: float = 2.0) -> None:
    out_path = out_path.with_suffix(".wav")
    framerate = 24000
    nframes = int(seconds * framerate)
    with contextlib.closing(wave.open(str(out_path), "w")) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(framerate)
        w.writeframes(b"\x00\x00" * nframes)


def narrate_slides(storyboard: dict[str, Any], out_dir: Path, *, voice: str = "af_heart") -> list[Path]:
    """Pick a backend and synthesize narration per slide.

    `voice` semantics differ per backend:
      - kokoro:  Kokoro voice id like 'af_heart', 'am_michael', 'bf_emma'
      - openai:  'alloy', 'echo', 'fable', 'onyx', 'nova', 'shimmer'
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    backend = _detect_backend()
    print(f"[narrate] backend={backend}")

    audio_paths: list[Path] = []
    for i, slide in enumerate(storyboard["slides"], start=1):
        text = (slide.get("narration") or slide.get("title") or "").strip()
        # Default extension; kokoro/silence rewrite to .wav
        path = out_dir / f"slide_{i:03d}.mp3"
        if not text:
            _silent_wav(path, 2.0)
            audio_paths.append(out_dir / f"slide_{i:03d}.wav")
            continue
        if backend == "kokoro":
            k_voice = _OAI_TO_KOKORO.get(voice, voice)
            _kokoro(text, path, voice=k_voice)
            audio_paths.append(out_dir / f"slide_{i:03d}.wav")
        elif backend == "openai":
            _openai(text, path, voice=voice if voice.startswith(("alloy", "echo", "fable", "onyx", "nova", "shimmer")) else "alloy")
            audio_paths.append(path)
        else:
            _silent_wav(path, 2.0)
            audio_paths.append(out_dir / f"slide_{i:03d}.wav")
    return audio_paths
