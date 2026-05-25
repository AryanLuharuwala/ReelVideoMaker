"""
Combine PNG slides + audio tracks -> final MP4 with ffmpeg.
Each slide stays on screen for the duration of its narration.
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def _ffmpeg() -> str:
    # Prefer the imageio-ffmpeg static build — system ffmpeg may be a custom CUDA-only
    # build missing common encoder options like -crf.
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    raise RuntimeError("ffmpeg not found. `pip install imageio-ffmpeg` or install ffmpeg.")


def _ffprobe() -> str | None:
    return shutil.which("ffprobe")


def _audio_duration(path: Path) -> float:
    probe = _ffprobe()
    if probe:
        out = subprocess.check_output(
            [probe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
            text=True,
        )
        return float(json.loads(out)["format"]["duration"])
    # Fallback via ffmpeg
    proc = subprocess.run([_ffmpeg(), "-i", str(path)], capture_output=True, text=True)
    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 5.0


def _slide_clip(png: Path, audio: Path, out_mp4: Path, fps: int) -> None:
    dur = _audio_duration(audio)
    cmd = [
        _ffmpeg(), "-y",
        "-loop", "1", "-framerate", str(fps), "-i", str(png),
        "-i", str(audio),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        "-tune", "stillimage",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-t", f"{dur:.3f}",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def compose(pngs: list[Path], audios: list[Path], out_mp4: Path, *, fps: int = 30) -> Path:
    if len(pngs) != len(audios):
        raise ValueError(f"Slide/audio count mismatch: {len(pngs)} vs {len(audios)}")

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        clip_paths: list[Path] = []
        for i, (png, audio) in enumerate(zip(pngs, audios), start=1):
            clip_path = td / f"clip_{i:03d}.mp4"
            _slide_clip(png, audio, clip_path, fps=fps)
            clip_paths.append(clip_path)

        list_file = td / "concat.txt"
        list_file.write_text("\n".join(f"file '{p}'" for p in clip_paths))

        subprocess.run(
            [_ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
             "-c", "copy", "-movflags", "+faststart", str(out_mp4)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    return out_mp4
