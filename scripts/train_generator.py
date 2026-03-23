#!/usr/bin/env python3
"""
train_generator.py — fine-tune Mistral 7B with LoRA on the Shakespeare dataset.
Needs a GPU (designed for Google Colab).

    python scripts/train_generator.py
    python scripts/train_generator.py --config config/config.yaml
    python scripts/train_generator.py --epochs 3 --lr 1e-5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

from storywriter.data.loader import load_generator_dataset
from storywriter.training.finetune_lora import get_lora_config, get_training_args, format_training_sample
from storywriter.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Mistral 7B with LoRA for Shakespeare-style generation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    gen_cfg = cfg["generator"]
    train_cfg = gen_cfg["training"]
    paths = cfg["paths"]

    # Override config with CLI args if provided
    if args.epochs:
        train_cfg["num_epochs"] = args.epochs
    if args.lr:
        train_cfg["learning_rate"] = args.lr

    output_dir = args.output_dir or paths["models"]["lora_adapter"]

    print("─" * 60)
    print("StoryWriter — Generator Fine-tuning")
    print("─" * 60)
    print(f"Base model  : {paths['models']['base_model']}")
    print(f"Training data: {paths['data']['generator_train']}")
    print(f"Output dir  : {output_dir}")
    print(f"Epochs      : {train_cfg['num_epochs']}")
    print(f"Learning rate: {train_cfg['learning_rate']}")
    print("─" * 60)

    # ── Load dataset ──────────────────────────────────────────────────────────
    datasets = load_generator_dataset(
        train_dir=paths["data"]["generator_train"],
        val_split=cfg["preprocessing"]["val_split"],
        seed=train_cfg["seed"],
    )
    print(f"Train samples: {len(datasets['train'])} | Val samples: {len(datasets['validation'])}")

    # ── Load model ────────────────────────────────────────────────────────────
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=train_cfg.get("load_in_4bit", True),
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(paths["models"]["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        paths["models"]["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, get_lora_config(gen_cfg["lora"]))
    model.print_trainable_parameters()

    # ── Format dataset ────────────────────────────────────────────────────────
    def _fmt(sample):
        return format_training_sample(sample, tokenizer)

    train_dataset = datasets["train"].map(_fmt)
    val_dataset = datasets["validation"].map(_fmt)

    # ── Train ─────────────────────────────────────────────────────────────────
    training_args = get_training_args(output_dir=output_dir, cfg=train_cfg)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=output_dir,
            max_seq_length=train_cfg.get("max_seq_length", 1024),
            dataset_text_field="text",
        ),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"\nModel saved to: {output_dir}")


if __name__ == "__main__":
    main()
