"""
LTX-Video runner.
- Single shot t2v up to ~10s (257 frames @ 24fps).
- Chain mode: links multiple segments via image-to-video on the last frame of the
  previous segment. Total length = chain_count * single_clip_seconds.

Usage:
  python -m ltx_runner --prompt "..." --frames 161 --output out.mp4
  python -m ltx_runner --prompt "..." --frames 161 --chain 6 --output out.mp4
"""
import argparse
import os
import sys
import gc
import subprocess
import tempfile
from pathlib import Path

import torch
import numpy as np


ASPECT_RES = {
    "16:9": (480, 832),
    "9:16": (832, 480),
    "1:1":  (640, 640),
    "4:3":  (576, 768),
    "3:4":  (768, 576),
}


def round_frames_ltx(f: int) -> int:
    f = ((f - 1) // 8) * 8 + 1
    return max(9, min(257, f))


def load_pipe_t2v(model: str):
    from diffusers import LTXPipeline
    pipe = LTXPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    try: pipe.vae.enable_tiling()
    except Exception: pass
    return pipe


def load_pipe_i2v(model: str):
    from diffusers import LTXImageToVideoPipeline
    pipe = LTXImageToVideoPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    pipe.enable_sequential_cpu_offload()
    try: pipe.vae.enable_tiling()
    except Exception: pass
    return pipe


def free():
    gc.collect()
    torch.cuda.empty_cache()


def gen_t2v(pipe, prompt, negative, h, w, frames, steps, guidance, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out = pipe(
        prompt=prompt, negative_prompt=negative,
        height=h, width=w, num_frames=frames,
        num_inference_steps=steps, guidance_scale=guidance,
        generator=gen,
    ).frames[0]
    return out  # list of PIL images


def gen_i2v(pipe, init_image, prompt, negative, h, w, frames, steps, guidance, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out = pipe(
        image=init_image,
        prompt=prompt, negative_prompt=negative,
        height=h, width=w, num_frames=frames,
        num_inference_steps=steps, guidance_scale=guidance,
        generator=gen,
    ).frames[0]
    return out


def save_clip(frames, path: str, fps: int):
    from diffusers.utils import export_to_video
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    export_to_video(frames, path, fps=fps)


def faststart(path: str):
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = "ffmpeg"
    tmp = path + ".tmp.mp4"
    subprocess.run(
        [ffmpeg, "-y", "-i", path,
         "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if Path(tmp).exists():
        Path(tmp).replace(path)


def concat_videos(parts, out_path: str):
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = "ffmpeg"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p)}'\n")
        list_path = f.name
    subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", list_path,
         "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    os.unlink(list_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default="worst quality, inconsistent motion, blurry, jittery, distorted")
    ap.add_argument("--aspect", default="16:9", choices=list(ASPECT_RES))
    ap.add_argument("--frames", type=int, default=121)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chain", type=int, default=1,
                    help="number of segments. >1 chains via image-to-video on last frame")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="Lightricks/LTX-Video",
                    help="HF model. Try Lightricks/LTX-Video-0.9.7-distilled for speed.")
    args = ap.parse_args()

    h, w = ASPECT_RES[args.aspect]
    frames = round_frames_ltx(args.frames)

    out_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    os.makedirs(out_dir, exist_ok=True)

    if args.chain <= 1:
        print(f"[ltx] t2v: {frames}f {w}x{h} steps={args.steps}", flush=True)
        pipe = load_pipe_t2v(args.model)
        clip = gen_t2v(pipe, args.prompt, args.negative, h, w, frames, args.steps, args.guidance, args.seed)
        save_clip(clip, args.output, args.fps)
        faststart(args.output)
        print(f"[ltx] saved {args.output}", flush=True)
        return 0

    # Chain mode
    parts = []
    base = os.path.splitext(args.output)[0]
    print(f"[ltx-chain] {args.chain} segments x {frames}f = ~{args.chain*frames/args.fps:.1f}s", flush=True)

    # Segment 1: t2v
    pipe_t2v = load_pipe_t2v(args.model)
    print(f"[ltx-chain] seg 1/{args.chain} (t2v)", flush=True)
    clip = gen_t2v(pipe_t2v, args.prompt, args.negative, h, w, frames, args.steps, args.guidance, args.seed)
    last_frame = clip[-1]
    part_path = f"{base}_seg1.mp4"
    save_clip(clip, part_path, args.fps)
    faststart(part_path)
    parts.append(part_path)
    del pipe_t2v; free()

    # Subsequent segments: i2v from last frame
    pipe_i2v = load_pipe_i2v(args.model)
    for i in range(2, args.chain + 1):
        print(f"[ltx-chain] seg {i}/{args.chain} (i2v)", flush=True)
        clip = gen_i2v(pipe_i2v, last_frame, args.prompt, args.negative, h, w, frames, args.steps, args.guidance, args.seed + i)
        last_frame = clip[-1]
        part_path = f"{base}_seg{i}.mp4"
        save_clip(clip, part_path, args.fps)
        faststart(part_path)
        parts.append(part_path)
    del pipe_i2v; free()

    print(f"[ltx-chain] concatenating {len(parts)} clips -> {args.output}", flush=True)
    concat_videos(parts, args.output)
    # Keep individual segments for debugging; comment next 2 lines to delete them
    # for p in parts: os.unlink(p)
    print(f"[ltx-chain] done: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
