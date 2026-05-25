"""
Run a vision-language model over each scene's representative frame to describe what's
actually visible (code on screen, diagram, slide, talking head, demo, etc).

Heavy — meant to run on the rtxserver in the `omni` conda env where Qwen2.5-VL is
already downloaded. Skips automatically if torch+transformers aren't available.

Writes <vdir>/scene_captions.json:
  [{"id": 0, "frame": "scene_0000.png",
    "visual_kind": "screen_recording_code" | "talking_head" | "slide" | "diagram" | "demo" | "other",
    "caption": "Editor showing useState definition with three lines of JSX",
    "ocr": "..."  # optional, only when text is present
   }, ...]
"""
import json
from pathlib import Path


CAPTION_INSTRUCTION = (
    "You label a frame from a YouTube tutorial video. Respond as compact JSON with keys:\n"
    "  visual_kind: one of [screen_recording_code, terminal, slide, diagram, talking_head, demo, animation, other]\n"
    "  caption:     one sentence, factual, of what is on screen\n"
    "  ocr:         visible text on screen if any, else empty string\n"
    "Return only the JSON object."
)


def caption_keyframes(vdir: str | Path, *, model_path: str | None = None) -> list[dict]:
    vdir = Path(vdir)
    scenes_path = vdir / "scenes.json"
    if not scenes_path.exists():
        raise FileNotFoundError("run keyframes.extract_keyframes first")
    scenes = json.loads(scenes_path.read_text())

    try:
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    except ImportError:
        raise RuntimeError("Install torch + transformers in the active env to run VLM captioning.")

    # Default to the Qwen2.5-VL weights we already have under aryan/OmniWeaving/ckpts/text_encoder/llm
    if model_path is None:
        candidates = [
            "/var/tmp/nishkal/aryan/OmniWeaving/ckpts/text_encoder/llm",
            "Qwen/Qwen2.5-VL-7B-Instruct",
        ]
        model_path = next((p for p in candidates if Path(p).exists()), candidates[-1])

    proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    ).eval()

    out: list[dict] = []
    for s in scenes:
        img_path = vdir / "keyframes" / s["frame"]
        msg = [
            {"role": "user", "content": [
                {"type": "image", "image": str(img_path)},
                {"type": "text", "text": CAPTION_INSTRUCTION},
            ]},
        ]
        text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[str(img_path)], return_tensors="pt").to(model.device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        gen = proc.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        # Try to coerce into JSON; on failure, store as caption only.
        try:
            obj = json.loads(gen)
        except Exception:
            obj = {"visual_kind": "other", "caption": gen, "ocr": ""}
        obj["id"] = s["id"]
        obj["frame"] = s["frame"]
        obj["start"] = s["start"]
        obj["end"] = s["end"]
        out.append(obj)

    (vdir / "scene_captions.json").write_text(json.dumps(out, indent=2))
    return out
