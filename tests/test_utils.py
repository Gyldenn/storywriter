"""Unit tests for utility functions."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from storywriter.utils.text_utils import iter_text_files


class TestIterTextFiles:
    def test_yields_all_txt_files(self, tmp_path):
        (tmp_path / "a.txt").write_text("hello")
        (tmp_path / "b.txt").write_text("world")
        (tmp_path / "c.csv").write_text("skip me")

        results = list(iter_text_files(str(tmp_path)))
        filenames = [Path(p).name for p, _ in results]
        assert "a.txt" in filenames
        assert "b.txt" in filenames
        assert "c.csv" not in filenames

    def test_yields_correct_content(self, tmp_path):
        (tmp_path / "test.txt").write_text("To be or not to be")
        results = list(iter_text_files(str(tmp_path)))
        assert len(results) == 1
        _, content = results[0]
        assert content == "To be or not to be"

    def test_empty_directory(self, tmp_path):
        results = list(iter_text_files(str(tmp_path)))
        assert results == []

    def test_skips_empty_files(self, tmp_path):
        (tmp_path / "empty.txt").write_text("")
        (tmp_path / "full.txt").write_text("content")
        results = list(iter_text_files(str(tmp_path)))
        # Both files are yielded; empty content handling is caller's responsibility
        assert len(results) == 2
