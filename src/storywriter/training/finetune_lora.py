"""
LoRA fine-tuning config for Mistral 7B — builds PEFT and TrainingArguments
objects from the central config so the notebooks stay clean.
"""

from __future__ import annotations

from typing import Any

from peft import LoraConfig, TaskType
from transformers import TrainingArguments


def get_lora_config(cfg: dict[str, Any] | None = None) -> LoraConfig:
    """Build a LoRA configuration from the project config dictionary.

    Parameters
    ----------
    cfg : dict, optional
        The ``generator.lora`` section of ``config.yaml``. When *None*,
        sensible defaults matching the original training run are used.

    Returns
    -------
    LoraConfig
        Ready-to-use PEFT LoRA configuration.
    """
    if cfg is None:
        cfg = {}

    return LoraConfig(
        r=cfg.get("r", 32),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )


def get_training_args(
    output_dir: str,
    cfg: dict[str, Any] | None = None,
) -> TrainingArguments:
    """Build Hugging Face TrainingArguments for LoRA fine-tuning.

    Parameters
    ----------
    output_dir : str
        Directory where checkpoints will be saved.
    cfg : dict, optional
        The ``generator.training`` section of ``config.yaml``.

    Returns
    -------
    TrainingArguments
    """
    if cfg is None:
        cfg = {}

    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.get("num_epochs", 2),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 8),
        learning_rate=cfg.get("learning_rate", 2e-5),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.03),
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        seed=cfg.get("seed", 42),
    )


def format_training_sample(sample: dict, tokenizer) -> dict:
    """Format a raw text sample into the Mistral instruct format.

    Parameters
    ----------
    sample : dict
        Must contain a ``"text"`` key with the Shakespeare passage.
    tokenizer : PreTrainedTokenizer
        The model tokenizer (used to apply chat template).

    Returns
    -------
    dict
        Dictionary with a ``"text"`` key containing the formatted string.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a master of Elizabethan prose. Write rich, authentic "
                "Shakespeare-style passages using archaic language, metaphor, and "
                "iambic rhythm."
            ),
        },
        {"role": "user", "content": "Write a Shakespeare-style passage."},
        {"role": "assistant", "content": sample["text"]},
    ]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False)
    return {"text": formatted}
