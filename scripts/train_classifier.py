#!/usr/bin/env python3
"""
train_classifier.py — train the RoBERTa Shakespeare style classifier.

    python scripts/train_classifier.py
    python scripts/train_classifier.py --epochs 6 --batch-size 16
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer
from functools import partial

from storywriter.data.loader import load_classifier_dataset
from storywriter.training.train_classifier import (
    get_classifier_training_args,
    tokenize_function,
    compute_metrics,
)
from storywriter.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the RoBERTa Shakespeare classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    clf_cfg = cfg["classifier"]
    train_cfg = clf_cfg["training"]
    paths = cfg["paths"]
    data_paths = paths["data"]

    if args.epochs:
        train_cfg["num_epochs"] = args.epochs
    if args.batch_size:
        train_cfg["per_device_train_batch_size"] = args.batch_size

    output_dir = args.output_dir or paths["models"]["classifier"]

    print("─" * 60)
    print("StoryWriter — Classifier Training")
    print("─" * 60)
    print(f"Base model: {clf_cfg['base_model_id']}")
    print(f"Output dir: {output_dir}")
    print(f"Epochs    : {train_cfg['num_epochs']}")
    print("─" * 60)

    # ── Load dataset ──────────────────────────────────────────────────────────
    classifier_train_dir = Path(data_paths["classifier_train"])
    datasets = load_classifier_dataset(
        positives_dir=str(classifier_train_dir / "positives"),
        negatives_coarse_dir=str(classifier_train_dir / "negatives_coarse"),
        negatives_fine_dir=str(classifier_train_dir / "negatives_fine"),
        val_split=cfg["preprocessing"]["val_split"],
        seed=train_cfg["seed"],
    )
    print(f"Train: {len(datasets['train'])} samples | Val: {len(datasets['validation'])} samples")

    label_counts = {
        "positive (shakespeare)": sum(1 for x in datasets["train"]["label"] if x == 1),
        "negative (non-shakespeare)": sum(1 for x in datasets["train"]["label"] if x == 0),
    }
    print(f"Label distribution (train): {label_counts}")

    # ── Tokenize ──────────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(clf_cfg["base_model_id"])
    _tokenize = partial(tokenize_function, tokenizer=tokenizer, max_length=512)
    tokenized = datasets.map(_tokenize, batched=True)

    # ── Load model ────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        clf_cfg["base_model_id"],
        num_labels=clf_cfg["num_labels"],
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    training_args = get_classifier_training_args(output_dir=output_dir, cfg=train_cfg)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(output_dir)
    print(f"\nClassifier saved to: {output_dir}")

    # Final evaluation
    metrics = trainer.evaluate()
    print(f"\nFinal validation metrics: {metrics}")


if __name__ == "__main__":
    main()
