"""Unit tests for data preprocessing utilities."""

import os
import tempfile
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from storywriter.utils.text_utils import chunk_text, clean_text, strip_prompt_prefix
from storywriter.data.preprocessing import build_generator_dataset


class TestCleanText:
    def test_strips_leading_trailing_whitespace(self):
        assert clean_text("  hello world  ") == "hello world"

    def test_collapses_multiple_blank_lines(self):
        text = "line one\n\n\n\nline two"
        result = clean_text(text)
        assert "\n\n\n" not in result

    def test_normalizes_horizontal_whitespace(self):
        text = "word1    word2\t\tword3"
        result = clean_text(text)
        assert "  " not in result

    def test_empty_string(self):
        assert clean_text("") == ""


class TestChunkText:
    def test_basic_chunking(self):
        text = " ".join([f"word{i}" for i in range(200)])
        chunks = chunk_text(text, chunk_size=50, overlap=10)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.split()) <= 50

    def test_overlap_between_consecutive_chunks(self):
        words = [f"w{i}" for i in range(100)]
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=20, overlap=5)
        # First chunk ends with words[19], second chunk starts at words[15]
        end_of_first = chunks[0].split()[-5:]
        start_of_second = chunks[1].split()[:5]
        assert end_of_first == start_of_second

    def test_short_text_returns_single_chunk(self):
        text = "To be or not to be that is the question"
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        assert len(chunks) == 1

    def test_empty_text_returns_empty_list(self):
        assert chunk_text("", chunk_size=50) == []

    def test_min_chunk_size_filters_short_tail(self):
        words = [f"w{i}" for i in range(60)]
        text = " ".join(words)
        # With chunk_size=50 and overlap=10, second chunk would only have 20 words
        chunks = chunk_text(text, chunk_size=50, overlap=10, min_chunk_size=30)
        # Tail chunk with only 20 words should be dropped
        assert all(len(c.split()) >= 30 for c in chunks)


class TestStripPromptPrefix:
    def test_strips_known_prefix(self):
        prompt = "Write in Shakespeare's style: "
        text = prompt + "To be or not to be"
        assert strip_prompt_prefix(text, prompt) == "To be or not to be"

    def test_no_prefix_returns_unchanged(self):
        text = "To be or not to be"
        assert strip_prompt_prefix(text, "Some other prefix: ") == text

    def test_empty_prefix(self):
        text = "hello world"
        assert strip_prompt_prefix(text, "") == text


class TestBuildGeneratorDataset:
    def test_creates_output_files(self, tmp_path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        out_dir = tmp_path / "processed"

        # Write a sample text with enough words
        sample = " ".join([f"word{i}" for i in range(600)])
        (raw_dir / "sample.txt").write_text(sample)

        n = build_generator_dataset(
            raw_dir=str(raw_dir),
            output_dir=str(out_dir),
            chunk_size=100,
            overlap=10,
        )
        assert n > 0
        output_files = list(out_dir.glob("*.txt"))
        assert len(output_files) == n

    def test_empty_raw_dir_produces_no_files(self, tmp_path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        out_dir = tmp_path / "processed"

        n = build_generator_dataset(str(raw_dir), str(out_dir))
        assert n == 0
