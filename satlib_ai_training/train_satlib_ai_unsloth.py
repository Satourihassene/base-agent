#!/usr/bin/env python3
"""
Reproducible Unsloth QLoRA + GRPO fine-tuning and GGUF (Q4_K_M) export script
for satlib-ai, enforcing AICR-SEC-06 (safetensors + pinned commit SHA + trust_remote_code=False).
"""

import os
import pathlib
import re
from dotenv import load_dotenv

load_dotenv()

# AICR-SEC-06: Pinned commit SHA & safetensors-only policy
BASE_MODEL_ID = os.getenv("SATLIB_BASE_MODEL_ID", "unsloth/gemma-4-E2B-it")
BASE_MODEL_REVISION = os.getenv("SATLIB_BASE_MODEL_REV", "0314792d7f1f7e229411f620751375812bb9faf2").strip()
if not re.fullmatch(r"[0-9a-f]{40}", BASE_MODEL_REVISION.lower()):
    raise RuntimeError(
        f"AICR-SEC-06 violation: SATLIB_BASE_MODEL_REV must be a pinned 40-char commit SHA, got {BASE_MODEL_REVISION!r}"
    )
HF_TOKEN = os.getenv("HF_TOKEN", "")
DATASET_PATH = pathlib.Path(__file__).resolve().parent / "data" / "sample_train.jsonl"
OUTPUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs" / "satlib-ai-v3"


def main() -> None:
    from datasets import load_dataset
    from unsloth import FastLanguageModel
    from trl import GRPOConfig, GRPOTrainer
    from generate_reward import grpo_reward_func

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Run build_dataset.py first: {DATASET_PATH}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        max_seq_length=2048,
        load_in_4bit=True,
        trust_remote_code=False,  # AICR-SEC-06: never execute untrusted remote code
        token=HF_TOKEN or None,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    ds = load_dataset("json", data_files=str(DATASET_PATH), split="train")
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[grpo_reward_func],
        args=GRPOConfig(
            output_dir=str(OUTPUT_DIR),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            max_steps=60,
            learning_rate=5e-6,
            logging_steps=5,
        ),
        train_dataset=ds,
    )
    trainer.train()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # 2-Layer satlib-agent export: save lightweight PEFT LoRA adapter (~20-60 MB) for GGUF conversion
    # via llama.cpp convert_lora_to_gguf.py -> satlib-agent-lora.gguf (avoids re-uploading 3 GB base).
    lora_dir = OUTPUT_DIR / "lora_safetensors"
    model.save_pretrained(str(lora_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved satlib-agent LoRA adapter (safetensors) to {lora_dir}")
    print("Next: convert via llama.cpp convert_lora_to_gguf.py --outfile satlib-agent-lora.gguf and publish under latest.json -> agent_lora")


if __name__ == "__main__":
    main()
