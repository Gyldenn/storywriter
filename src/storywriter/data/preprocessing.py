"""
Data preprocessing — reads raw Shakespeare texts, chunks them, and writes
the results to data/processed/ for fine-tuning and classification.
"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path

from ..utils.text_utils import chunk_text, clean_text


def build_generator_dataset(
    raw_dir: str,
    output_dir: str,
    chunk_size: int = 512,
    overlap: int = 64,
    seed: int = 42,
) -> int:
    """Parse raw Shakespeare files and produce chunked training samples.

    Each chunk is saved as an individual .txt file, named sequentially.

    Parameters
    ----------
    raw_dir : str
        Path to ``data/raw/`` with original Shakespeare .txt files.
    output_dir : str
        Destination directory (will be created if needed).
    chunk_size : int
        Words per chunk (default 512 matches Mistral fine-tuning context).
    overlap : int
        Overlapping words between consecutive chunks to preserve context.
    seed : int
        Seed for shuffling the output.

    Returns
    -------
    int
        Total number of chunks written.
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_chunks: list[str] = []

    for filepath in sorted(raw_dir.rglob("*.txt")):
        raw_text = filepath.read_text(encoding="utf-8", errors="replace")
        cleaned = clean_text(raw_text)
        chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)
        all_chunks.extend(chunks)

    # Shuffle for randomized training order
    rng = random.Random(seed)
    rng.shuffle(all_chunks)

    for idx, chunk in enumerate(all_chunks):
        out_path = output_dir / f"chunk_{idx:05d}.txt"
        out_path.write_text(chunk, encoding="utf-8")

    return len(all_chunks)


def build_classifier_dataset(
    positives_raw_dir: str,
    negatives_raw_dirs: list[str],
    output_base_dir: str,
    chunk_size: int = 256,
    overlap: int = 32,
    seed: int = 42,
) -> dict[str, int]:
    """Build the classifier dataset by chunking positive and negative samples.

    Parameters
    ----------
    positives_raw_dir : str
        Directory of raw positive (authentic Shakespeare) .txt files.
    negatives_raw_dirs : list[str]
        One or more directories of negative (non-Shakespeare) .txt files.
        Files from the first directory go to ``negatives_coarse/``,
        files from subsequent directories go to ``negatives_fine/``.
    output_base_dir : str
        Base output directory; subdirs ``positives/``, ``negatives_coarse/``,
        and (optionally) ``negatives_fine/`` will be created.
    chunk_size : int
        Words per chunk. Shorter chunks give the classifier more context variety.
    overlap : int
        Overlapping words between chunks.
    seed : int
        Seed for shuffling.

    Returns
    -------
    dict[str, int]
        Chunk count per output directory.
    """
    output_base_dir = Path(output_base_dir)
    counts: dict[str, int] = {}

    # Positives
    counts["positives"] = _process_directory(
        src=positives_raw_dir,
        dst=output_base_dir / "positives",
        chunk_size=chunk_size,
        overlap=overlap,
        seed=seed,
    )

    # Negatives
    subdir_names = ["negatives_coarse"] + [f"negatives_fine_{i}" for i in range(1, len(negatives_raw_dirs))]
    for src_dir, subdir_name in zip(negatives_raw_dirs, subdir_names):
        counts[subdir_name] = _process_directory(
            src=src_dir,
            dst=output_base_dir / subdir_name,
            chunk_size=chunk_size,
            overlap=overlap,
            seed=seed,
        )

    return counts


# ─── Internal helpers ──────────────────────────────────────────────────────────

def _process_directory(
    src: str,
    dst: Path,
    chunk_size: int,
    overlap: int,
    seed: int,
) -> int:
    """Chunk all .txt files in *src* and write results to *dst*. Returns chunk count."""
    src = Path(src)
    dst.mkdir(parents=True, exist_ok=True)

    all_chunks: list[str] = []
    for filepath in sorted(src.rglob("*.txt")):
        raw = filepath.read_text(encoding="utf-8", errors="replace")
        all_chunks.extend(chunk_text(clean_text(raw), chunk_size=chunk_size, overlap=overlap))

    rng = random.Random(seed)
    rng.shuffle(all_chunks)

    for idx, chunk in enumerate(all_chunks):
        (dst / f"chunk_{idx:05d}.txt").write_text(chunk, encoding="utf-8")

    return len(all_chunks)
