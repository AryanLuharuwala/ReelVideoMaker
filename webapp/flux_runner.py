"""
FLUX 2 runner. Local-first.

Default: FLUX.2-klein on the 4090 with sequential CPU offload (~30-60s per 1024x1024).
Override via env:

  FLUX_BACKEND=local     (default — use diffusers Flux2Pipeline / FluxPipeline)
  FLUX_BACKEND=api       (BFL hosted; needs BFL_API_KEY)

  FLUX_LOCAL_MODEL=black-forest-labs/FLUX.2-klein   (default)
                  =black-forest-labs/FLUX.2-dev     (32B; needs bnb 4-bit, set FLUX_BNB4=1)
                  =black-forest-labs/FLUX.1-dev     (fallback if FLUX.2 not approved)
                  =black-forest-labs/FLUX.1-schnell (4-step open variant)

  FLUX_BNB4=1            (load with bitsandbytes nf4 quant; needed for FLUX.2-dev on 24GB)

API-mode model picker (only used if FLUX_BACKEND=api):
  FLUX_MODEL=flux-2-pro  (default)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import httpx


BFL_BASE = os.environ.get("BFL_BASE_URL", "https://api.bfl.ai/v1")
POLL_INTERVAL_S = 2.0
POLL_TIMEOUT_S = 600


# ---------- LOCAL ----------------------------------------------------------

def _pick_pipeline_class(model_id: str):
    """FLUX.2 → Flux2Pipeline; FLUX.1 → FluxPipeline. Pick automatically."""
    from diffusers import FluxPipeline
    is_flux2 = "flux.2" in model_id.lower() or "flux-2" in model_id.lower()
    if is_flux2:
        try:
            from diffusers import Flux2Pipeline
            return Flux2Pipeline
        except ImportError:
            print("[flux] WARN: Flux2Pipeline not in this diffusers; falling back to FluxPipeline (may fail).")
    return FluxPipeline


def _build_local_pipe(model_id: str):
    import torch
    cls = _pick_pipeline_class(model_id)

    if os.environ.get("FLUX_BNB4") in {"1", "true", "yes"}:
        # Load transformer + text encoder with bnb nf4 quant. Needed for FLUX.2-dev on 24GB.
        from diffusers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        pipe = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                   transformer_kwargs={"quantization_config": bnb})
    else:
        pipe = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16)

    # Sequential offload streams each block to GPU on demand. Peak VRAM stays
    # well under 16GB even for FLUX.2-klein at 1024x1024.
    pipe.enable_sequential_cpu_offload()
    try: pipe.vae.enable_tiling()
    except Exception: pass
    return pipe


def _generate_local(args) -> None:
    import torch
    model_id = os.environ.get("FLUX_LOCAL_MODEL", "black-forest-labs/FLUX.2-klein")
    print(f"[flux] (local) loading {model_id}", flush=True)
    pipe = _build_local_pipe(model_id)

    gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
    print(f"[flux] (local) {args.width}x{args.height} steps={args.steps}", flush=True)
    image = pipe(
        prompt=args.prompt,
        width=args.width, height=args.height,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=gen,
    ).images[0]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"[flux] saved {out}", flush=True)


# ---------- HOSTED API -----------------------------------------------------

def _generate_api(args) -> None:
    key = os.environ.get("BFL_API_KEY")
    if not key:
        raise RuntimeError("BFL_API_KEY required for FLUX_BACKEND=api")
    model = os.environ.get("FLUX_MODEL", args.model_api)
    url = f"{BFL_BASE}/{model}"

    payload = {"prompt": args.prompt, "width": args.width, "height": args.height,
               "seed": args.seed, "output_format": "png"}
    if args.steps: payload["steps"] = args.steps
    if args.guidance: payload["guidance"] = args.guidance

    print(f"[flux-api] POST {url}", flush=True)
    r = httpx.post(url, headers={"x-key": key}, json=payload, timeout=60)
    r.raise_for_status()
    body = r.json()
    task_id = body.get("id") or body.get("task_id")
    polling_url = body.get("polling_url") or f"{BFL_BASE}/get_result?id={task_id}"

    deadline = time.time() + POLL_TIMEOUT_S
    while time.time() < deadline:
        time.sleep(POLL_INTERVAL_S)
        rr = httpx.get(polling_url, headers={"x-key": key}, timeout=30)
        rr.raise_for_status()
        st = rr.json()
        if st.get("status") == "Ready":
            data = httpx.get(st["result"]["sample"], timeout=120).content
            out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            print(f"[flux-api] saved {out}", flush=True)
            return
        if st.get("status") in ("Error", "Failed", "Content Moderated", "Request Moderated"):
            raise RuntimeError(f"[flux-api] task failed: {st}")
        print(f"[flux-api] {st.get('status','...')}", flush=True)
    raise RuntimeError("[flux-api] timeout")


def _round32(x: int) -> int:
    return max(256, (x // 32) * 32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-api", default="flux-2-pro")
    args = ap.parse_args()
    args.width = _round32(args.width)
    args.height = _round32(args.height)

    backend = os.environ.get("FLUX_BACKEND", "local").lower()
    if backend == "api":
        _generate_api(args)
    else:
        _generate_local(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
