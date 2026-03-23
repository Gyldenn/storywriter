"""Dataset loaders — read preprocessed text files into Hugging Face Datasets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from datasets import Dataset, DatasetDict


def load_generator_dataset(
    train_dir: str,
    val_split: float = 0.2,
    seed: int = 42,
) -> DatasetDict:
    """Load the story-generator training corpus from a directory of .txt files.

    Parameters
    ----------
    train_dir : str
        Path to ``data/processed/generator_train/`` containing .txt chunks.
    val_split : float
        Fraction of samples to hold out for validation.
    seed : int
        Random seed for reproducible splitting.

    Returns
    -------
    DatasetDict
        With ``"train"`` and ``"validation"`` splits, each having a ``"text"`` column.
    """
    texts = _read_txt_files(train_dir)
    if not texts:
        raise ValueError(f"No .txt files found in {train_dir}")

    dataset = Dataset.from_dict({"text": texts})
    split = dataset.train_test_split(test_size=val_split, seed=seed)
    return DatasetDict({"train": split["train"], "validation": split["test"]})


def load_classifier_dataset(
    positives_dir: str,
    negatives_coarse_dir: str,
    negatives_fine_dir: Optional[str] = None,
    val_split: float = 0.2,
    seed: int = 42,
) -> DatasetDict:
    """Load labeled data for the Shakespeare-style classifier.

    Parameters
    ----------
    positives_dir : str
        Directory of authentic Shakespeare texts (label = 1).
    negatives_coarse_dir : str
        Directory of other-literature texts (label = 0).
    negatives_fine_dir : str, optional
        Directory of fine-grained negative samples (label = 0).
    val_split : float
        Fraction held out for validation.
    seed : int
        Random seed.

    Returns
    -------
    DatasetDict
        With ``"train"`` and ``"validation"`` splits, columns: ``text``, ``label``.
    """
    positives = [(t, 1) for t in _read_txt_files(positives_dir)]
    negatives = [(t, 0) for t in _read_txt_files(negatives_coarse_dir)]

    if negatives_fine_dir:
        negatives += [(t, 0) for t in _read_txt_files(negatives_fine_dir)]

    all_texts, all_labels = zip(*(positives + negatives))
    dataset = Dataset.from_dict({"text": list(all_texts), "label": list(all_labels)})
    split = dataset.train_test_split(test_size=val_split, seed=seed)
    return DatasetDict({"train": split["train"], "validation": split["test"]})


def load_benchmark_set(benchmark_dir: str) -> dict[str, list[str]]:
    """Load all benchmark condition sets from the benchmark directory.

    Parameters
    ----------
    benchmark_dir : str
        Path to ``data/benchmark/`` containing one subdirectory per condition.

    Returns
    -------
    dict[str, list[str]]
        Mapping from condition name to list of text samples.
    """
    benchmark_dir = Path(benchmark_dir)
    result: dict[str, list[str]] = {}

    for condition_dir in sorted(benchmark_dir.iterdir()):
        if condition_dir.is_dir():
            texts = _read_txt_files(str(condition_dir))
            result[condition_dir.name] = texts

    if not result:
        raise ValueError(f"No condition subdirectories found in {benchmark_dir}")

    return result


# ─── Internal helpers ──────────────────────────────────────────────────────────

def _read_txt_files(directory: str) -> list[str]:
    """Read all .txt files in *directory* and return their contents as strings."""
    directory = Path(directory)
    texts = []
    for filepath in sorted(directory.glob("*.txt")):
        try:
            content = filepath.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                texts.append(content)
        except OSError:
            continue
    return texts
