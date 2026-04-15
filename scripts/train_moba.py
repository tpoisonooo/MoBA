#!/usr/bin/env python3
"""
Lightweight continual pre-training script for MoBA.

Usage:
    python scripts/train_moba.py \
        --model Qwen/Qwen2.5-0.5B \
        --data data/train/corpus.parquet \
        --output_dir outputs/moba_demo \
        --moba_chunk_size 512 \
        --moba_topk 3 \
        --block_size 1024 \
        --num_train_epochs 3

Note:
    - This script requires `transformers`, `datasets`, `accelerate`.
    - For a real mid-train you should use much larger data (100B+ tokens).
      The default corpus here is tiny (~1M chars) and only serves as a demo.
"""
import os
import sys
import math
import argparse
from functools import partial

# Disable Inductor autotuning to avoid unstable Triton kernel crashes and reduce compile overhead.
os.environ["TORCHINDUCTOR_MAX_AUTOTUNE"] = "0"

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moba import register_moba, MoBAConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Continual pre-train a causal LM with MoBA attention."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="/home/konghuanjun/Qwen2.5-3B-Instruct",
        help="Base model name or local path",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/train/corpus.parquet",
        help="Path to the Parquet corpus produced by prepare_corpus.py",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/moba_demo",
        help="Directory to save checkpoints and the final model",
    )
    parser.add_argument(
        "--moba_chunk_size",
        type=int,
        default=2048,
        help="MoBA KV block size",
    )
    parser.add_argument(
        "--moba_topk",
        type=int,
        default=3,
        help="Number of top blocks each query attends to",
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=4096,
        help="Sequence length for packing (should be >= moba_chunk_size)",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=True,
        help="Use bf16 mixed precision",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--gpu_peak_flops",
        type=float,
        default=148e12,
        help="Peak GPU FLOPS in BF16/FP16 dense mode. Default 148e12 for NVIDIA H20.",
    )
    parser.add_argument(
        "--torch_compile",
        action="store_true",
        default=False,
        help="Compile the model with torch.compile to improve throughput",
    )
    return parser.parse_args()


class MFUTrainer(Trainer):
    """Custom Trainer that logs MFU for every training step."""

    def __init__(self, *args, gpu_peak_flops=148e12, **kwargs):
        super().__init__(*args, **kwargs)
        self.gpu_peak_flops = gpu_peak_flops
        self.model_params = sum(p.numel() for p in self.model.parameters())

    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        end_event.record()

        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)
        elapsed_sec = elapsed_ms / 1000.0

        # Compute throughput & MFU
        if "input_ids" in inputs:
            batch_size, seq_len = inputs["input_ids"].shape
        elif "labels" in inputs:
            batch_size, seq_len = inputs["labels"].shape
        else:
            return loss

        # Causal LM: ~6 * params * tokens FLOPs per step (forward + backward)
        flops_per_step = 6 * self.model_params * batch_size * seq_len
        actual_flops = flops_per_step / elapsed_sec
        mfu = actual_flops / self.gpu_peak_flops
        throughput = batch_size * seq_len / elapsed_sec

        if self.is_world_process_zero() and self.state.global_step > 0:
            print(
                f"[MFU] step={self.state.global_step:>4} "
                f"time={elapsed_sec*1000:>6.1f}ms "
                f"throughput={throughput:>7.0f} tok/s "
                f"MFU={mfu*100:>5.2f}%"
            )
        return loss


def group_texts(examples, block_size):
    """Concatenate all token lists and split into fixed-length chunks."""
    keys = list(examples.keys())
    concatenated = {k: sum(examples[k], []) for k in keys}
    total_length = len(concatenated[keys[0]])
    # Drop the remainder so total_length is divisible by block_size
    if total_length >= block_size:
        total_length = (total_length // block_size) * block_size
    result = {
        k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
        for k, t in concatenated.items()
    }
    return result


def main():
    args = parse_args()

    if args.block_size < args.moba_chunk_size:
        print(
            f"[Warn] block_size ({args.block_size}) < moba_chunk_size ({args.moba_chunk_size}). "
            "MoBA requires block_size >= moba_chunk_size for meaningful sparsity."
        )

    # 1. Register MoBA backend into transformers
    moba_cfg = MoBAConfig(
        moba_chunk_size=args.moba_chunk_size,
        moba_topk=args.moba_topk,
    )
    register_moba(moba_cfg)
    print(
        f"[MoBA] Registered attn backend 'moba' "
        f"(chunk_size={args.moba_chunk_size}, topk={args.moba_topk})"
    )

    # 2. Enable cuDNN TF32 only (cuBLAS TF32 crashes with torch.compile in this env)
    torch.backends.cudnn.allow_tf32 = True
    print("[CUDA] Enabled cuDNN TF32")

    # 3. Load tokenizer and model
    print(f"[Model] Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        attn_implementation="moba",
        device_map={"": "cuda"} if torch.cuda.is_available() else "auto",
    )
    if args.torch_compile:
        print("[Compile] Compiling model with torch.compile ...")
        model = torch.compile(model, mode="max-autotune-no-cudagraphs", fullgraph=False)
        print("[Compile] torch.compile applied.")
    model.config.use_cache = False
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Loaded. Total parameters: {total_params / 1e6:.2f}M")

    # 4. Load and preprocess dataset
    print(f"[Data] Loading corpus from {args.data} ...")
    ds = load_dataset("parquet", data_files=args.data, split="train")
    print(f"[Data] Raw documents: {len(ds)}")

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=False,
            add_special_tokens=True,
        )

    tokenized = ds.map(
        tokenize_function,
        batched=True,
        num_proc=4,
        remove_columns=ds.column_names,
        desc="Tokenizing",
    )

    block_size = min(args.block_size, tokenizer.model_max_length)
    group_fn = partial(group_texts, block_size=block_size)
    lm_dataset = tokenized.map(
        group_fn,
        batched=True,
        num_proc=4,
        desc="Packing",
    )
    print(f"[Data] Packed training examples: {len(lm_dataset)} (block_size={block_size})")

    # 5. Causal LM data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # 6. Compute training steps for save/warmup convenience
    total_batch_size = (
        args.per_device_train_batch_size
        * args.gradient_accumulation_steps
        * max(torch.cuda.device_count(), 1)
    )
    num_update_steps_per_epoch = max(1, len(lm_dataset) // total_batch_size)
    max_train_steps = math.ceil(num_update_steps_per_epoch * args.num_train_epochs)

    save_steps = min(args.save_steps, max_train_steps)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy="no",
        bf16=args.bf16,
        dataloader_num_workers=2,
        lr_scheduler_type="cosine",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )

    # 8. Trainer
    trainer = MFUTrainer(
        model=model,
        args=training_args,
        train_dataset=lm_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        gpu_peak_flops=args.gpu_peak_flops,
    )

    # 7. Train
    print("[Train] Starting training ...")
    trainer.train(resume_from_checkpoint=None)

    print("[Train] Done. No checkpoints or final model were saved (save_strategy='no').")


if __name__ == "__main__":
    main()
