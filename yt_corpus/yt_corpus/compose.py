"""
Given a script (list of sections with new narration + chosen source clip refs),
build the final video: source video slices, audio stripped, new TTS narration overlaid.

Script schema (the LLM produces this):
{
  "title": "...",
  "voice": "alloy",
  "sections": [
    {
      "narration": "Let's start with what useEffect actually does...",
      "clip": {
        "video_id": "Abc12345",
        "start": 17.4, "end": 31.2,
        "video_path": "/abs/path/to/video.mp4"
      }
    },
    ...
  ]
}

Each section duration = duration of its TTS narration. The chosen source clip is
trimmed (and time-stretched if needed) to that duration. Audio of the source clip
is dropped; only the new TTS is heard.
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [_ffmpeg(), "-i", str(path), "-f", "null", "-"],
        stderr=subprocess.STDOUT, text=True,
    )
    for line in out.splitlines():
        if "Duration:" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


_kokoro_pipeline = None


def _tts_backend() -> str:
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
    raise RuntimeError(
        "No TTS backend available. Install kokoro (`pip install kokoro soundfile`) "
        "or set OPENAI_API_KEY, or set TTS_BACKEND=silence to skip narration."
    )


def _tts(text: str, out_audio: Path, *, voice: str = "af_heart") -> Path:
    """Synthesize narration. Returns the actual file path written
    (extension may differ from `out_audio` depending on backend)."""
    backend = _tts_backend()
    if backend == "kokoro":
        global _kokoro_pipeline
        if _kokoro_pipeline is None:
            from kokoro import KPipeline
            _kokoro_pipeline = KPipeline(lang_code="a")
        import numpy as np
        import soundfile as sf
        chunks = [np.asarray(audio) for _gs, _ps, audio in _kokoro_pipeline(text, voice=voice)]
        if not chunks:
            raise RuntimeError("Kokoro produced no audio")
        wav = out_audio.with_suffix(".wav")
        sf.write(str(wav), np.concatenate(chunks), 24000)
        return wav
    if backend == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        ov = voice if voice in {"alloy", "echo", "fable", "onyx", "nova", "shimmer"} else "alloy"
        resp = client.audio.speech.create(model="tts-1", voice=ov, input=text, response_format="mp3")
        out_audio.write_bytes(resp.read())
        return out_audio
    raise RuntimeError(f"Unknown TTS backend: {backend}")


def _section_clip(section: dict, voice: str, out_path: Path, td: Path) -> Path:
    """Render one section: source video slice, stripped audio, TTS overlay."""
    narration = section["narration"].strip()
    clip = section["clip"]
    video_in = Path(clip["video_path"])
    src_a, src_b = float(clip["start"]), float(clip["end"])
    src_dur = max(0.5, src_b - src_a)

    # 1. TTS narration → audio file + measure its duration.
    tts_path = _tts(narration, td / "narr.mp3", voice=voice)
    tts_dur = _ffprobe_duration(tts_path)
    if tts_dur < 0.2:
        tts_dur = max(2.0, len(narration.split()) / 2.5)

    # 2. Trim or speed-adjust the source video to match TTS duration.
    setpts = src_dur / tts_dur if tts_dur > 0 else 1.0
    # cap stretching so we don't make things absurd
    setpts = max(0.5, min(2.0, setpts))
    target_dur = src_dur / setpts

    # If even after the setpts cap we can't hit tts_dur, we'll let ffmpeg loop the source.
    loop_flag = []
    if target_dur < tts_dur:
        # loop the source video to extend it
        loop_flag = ["-stream_loop", "-1"]

    silent_v = td / "video_only.mp4"
    cmd = [
        _ffmpeg(), "-y",
        *loop_flag,
        "-ss", f"{src_a:.3f}", "-i", str(video_in),
        "-vf", f"setpts={setpts:.4f}*PTS",
        "-t", f"{tts_dur:.3f}",
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        "-movflags", "+faststart",
        str(silent_v),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 3. Mux TTS audio in.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd2 = [
        _ffmpeg(), "-y",
        "-i", str(silent_v),
        "-i", str(tts_path),
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_path


def compose_from_script(script: dict, out_path: str | Path) -> Path:
    """End-to-end: render every section then concat."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    voice = script.get("voice", "alloy")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        section_files: list[Path] = []
        for i, section in enumerate(script["sections"], start=1):
            seg_dir = td / f"seg_{i:03d}"
            seg_dir.mkdir()
            seg_out = seg_dir / "section.mp4"
            _section_clip(section, voice, seg_out, seg_dir)
            section_files.append(seg_out)

        concat_list = td / "concat.txt"
        concat_list.write_text("\n".join(f"file '{p}'" for p in section_files))
        subprocess.run(
            [_ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
             "-c", "copy", "-movflags", "+faststart", str(out_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    return out_path
