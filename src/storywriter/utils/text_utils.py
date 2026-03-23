"""Text processing helpers — used across data loading, training, and inference."""

from __future__ import annotations

import re
from typing import Generator


def clean_text(text: str) -> str:
    """Normalize whitespace and remove common OCR/encoding artifacts.

    Parameters
    ----------
    text : str
        Raw input string.

    Returns
    -------
    str
        Cleaned string with normalized whitespace and stripped edges.
    """
    # Collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Normalize horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Remove common OCR artifacts
    text = re.sub(r"[^\x00-\x7F]+", lambda m: m.group() if _is_valid_unicode(m.group()) else "", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    min_chunk_size: int = 128,
) -> list[str]:
    """Split a long text into overlapping chunks by word boundary.

    Parameters
    ----------
    text : str
        Input text to split.
    chunk_size : int
        Target number of words per chunk.
    overlap : int
        Number of words shared between consecutive chunks.
    min_chunk_size : int
        Chunks shorter than this (in words) are discarded.

    Returns
    -------
    list[str]
        List of text chunks.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if len(chunk_words) < min_chunk_size:
            break
        chunks.append(" ".join(chunk_words))

    return chunks


def strip_prompt_prefix(text: str, prompt: str) -> str:
    """Remove a known prompt prefix from a model-generated text.

    Parameters
    ----------
    text : str
        Raw model output that may include the original prompt.
    prompt : str
        The prompt string that was prepended during generation.

    Returns
    -------
    str
        The model response with the prompt stripped.
    """
    if text.startswith(prompt):
        return text[len(prompt):].lstrip()
    return text


def iter_text_files(directory: str) -> Generator[tuple[str, str], None, None]:
    """Yield (filepath, content) pairs for all .txt files in a directory.

    Parameters
    ----------
    directory : str
        Path to scan recursively for .txt files.

    Yields
    ------
    tuple[str, str]
        ``(filepath, content)`` for each .txt file found.
    """
    from pathlib import Path

    for path in sorted(Path(directory).rglob("*.txt")):
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            yield str(path), content
        except OSError:
            continue


def _is_valid_unicode(s: str) -> bool:
    """Return True if *s* is meaningful unicode (not replacement chars)."""
    return "\ufffd" not in s
