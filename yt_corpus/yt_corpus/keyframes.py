"""
Scene-split each video, save one representative PNG per scene.
Writes <vdir>/scenes.json:
  [{"id": 0, "start": 0.0, "end": 12.3, "frame": "scene_0000.png"}, ...]
"""
import json
import subprocess
from pathlib import Path

import cv2  # opencv-python-headless


def _scene_boundaries(video_path: Path) -> list[tuple[float, float]]:
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector
    v = open_video(str(video_path))
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=27.0))
    sm.detect_scenes(v)
    scene_list = sm.get_scene_list()
    if not scene_list:
        # one-scene video — fall back to a single window
        return [(0.0, float(v.duration.get_seconds()))]
    return [(s[0].get_seconds(), s[1].get_seconds()) for s in scene_list]


def _grab_frame(video_path: Path, t_seconds: float, out_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t_seconds * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90, cv2.IMWRITE_PNG_COMPRESSION, 5])


def extract_keyframes(vdir: str | Path, *, sample_at: str = "mid") -> dict:
    """
    sample_at: "mid"  → frame at midpoint of each scene
               "start"→ first frame
               "end"  → last frame
    """
    vdir = Path(vdir)
    video = vdir / "video.mp4"
    out_dir = vdir / "keyframes"
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes = _scene_boundaries(video)

    records: list[dict] = []
    for i, (a, b) in enumerate(scenes):
        if sample_at == "start":
            t = a
        elif sample_at == "end":
            t = max(a, b - 0.1)
        else:
            t = (a + b) / 2
        png = out_dir / f"scene_{i:04d}.png"
        _grab_frame(video, t, png)
        records.append({"id": i, "start": float(a), "end": float(b), "frame": png.name})

    (vdir / "scenes.json").write_text(json.dumps(records, indent=2))
    return {"scenes": records}
