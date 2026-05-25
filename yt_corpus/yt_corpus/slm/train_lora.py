"""
LoRA fine-tune a small open model (Qwen2.5-3B-Instruct by default) on the Claude-bootstrapped
JSONL produced by prep_data.py. Runs on a single 24GB 4090 with bnb 4-bit + LoRA.

Install once on the rtxserver:
  pip install torch transformers accelerate peft bitsandbytes datasets trl

Run:
  python -m yt_corpus.slm.train_lora --data data/train.jsonl --out lora_out
"""
import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to train.jsonl produced by prep_data.py")
    ap.add_argument("--out", default="lora_out")
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import (AutoTokenizer, AutoModelForCausalLM,
                              BitsAndBytesConfig, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb,
        torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    ds = load_dataset("json", data_files=args.data, split="train")

    def format_row(row):
        return {"text": tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)}

    ds = ds.map(format_row, remove_columns=ds.column_names)

    train_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        optim="paged_adamw_32bit",
        max_grad_norm=1.0,
    )

    trainer = SFTTrainer(
        model=model, tokenizer=tok, args=train_args,
        train_dataset=ds, dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        packing=False,
    )
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"saved LoRA adapter to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
