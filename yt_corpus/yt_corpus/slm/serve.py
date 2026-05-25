"""
Serve the fine-tuned SLM as an OpenAI-compatible HTTP endpoint so script_writer.py
can call it with backend="local".

Two options:

A) vLLM (best throughput, OpenAI-compatible out of the box):
     pip install vllm
     python -m vllm.entrypoints.openai.api_server \
         --model Qwen/Qwen2.5-3B-Instruct \
         --enable-lora --lora-modules tutorial-lora=/path/to/lora_out \
         --port 8080
     # then in script_writer:
     #   LOCAL_SLM_URL=http://127.0.0.1:8080/v1
     #   LOCAL_SLM_MODEL=tutorial-lora

B) llama.cpp with the GGUF you can export:
     # 1. merge LoRA into base, export to GGUF, quantize Q4_K_M
     # 2. ./server -m model.gguf --port 8080
     # vLLM is easier; this is for super-low memory deploys

This file is a stub — pick A or B and run it from your shell. No Python wrapper needed
because both servers expose the OpenAI API directly.
"""
