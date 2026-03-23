"""Training configuration for the RoBERTa Shakespeare classifier."""

from __future__ import annotations

from typing import Any

from transformers import TrainingArguments


def get_classifier_training_args(
    output_dir: str,
    cfg: dict[str, Any] | None = None,
) -> TrainingArguments:
    """Build TrainingArguments for the RoBERTa classifier.

    Parameters
    ----------
    output_dir : str
        Directory for saving checkpoints.
    cfg : dict, optional
        The ``classifier.training`` section of ``config.yaml``.

    Returns
    -------
    TrainingArguments
    """
    if cfg is None:
        cfg = {}

    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.get("num_epochs", 4),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 8),
        per_device_eval_batch_size=16,
        learning_rate=cfg.get("learning_rate", 2e-5),
        weight_decay=cfg.get("weight_decay", 0.01),
        evaluation_strategy=cfg.get("evaluation_strategy", "epoch"),
        save_strategy=cfg.get("save_strategy", "epoch"),
        load_best_model_at_end=cfg.get("load_best_model_at_end", True),
        metric_for_best_model="f1",
        logging_steps=20,
        report_to="none",
        seed=cfg.get("seed", 42),
    )


def tokenize_function(examples: dict, tokenizer, max_length: int = 512) -> dict:
    """Tokenize text examples for the sequence classifier.

    Parameters
    ----------
    examples : dict
        Batch from a Hugging Face Dataset (must have a ``"text"`` key).
    tokenizer : PreTrainedTokenizer
        RoBERTa tokenizer.
    max_length : int
        Maximum sequence length (RoBERTa supports up to 512).

    Returns
    -------
    dict
        Tokenized batch ready for the Trainer.
    """
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )


def compute_metrics(eval_pred) -> dict[str, float]:
    """Compute accuracy, F1, precision and recall for the Trainer.

    Parameters
    ----------
    eval_pred : EvalPrediction
        Hugging Face Trainer evaluation output (logits + labels).

    Returns
    -------
    dict[str, float]
        Metrics dictionary expected by the Trainer.
    """
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="binary"),
        "precision": precision_score(labels, predictions, average="binary"),
        "recall": recall_score(labels, predictions, average="binary"),
    }
