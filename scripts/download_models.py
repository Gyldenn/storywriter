#!/usr/bin/env python3
"""
download_models.py — download Mistral 7B from Hugging Face Hub.
Needs HF_TOKEN set (or run `huggingface-cli login` first).

    HF_TOKEN=hf_... python scripts/download_models.py
    python scripts/download_models.py --save-dir outputs/models/mistral-7b
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from huggingface_hub import snapshot_download
from storywriter.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Mistral 7B model weights from Hugging Face Hub.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Hugging Face model ID (overrides config).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Local directory to save model files (overrides config).",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face access token. Falls back to HF_TOKEN env var.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    model_id = args.model_id or cfg["generator"]["base_model_id"]
    save_dir = args.save_dir or cfg["paths"]["models"]["base_model"]
    token = args.token or os.getenv("HF_TOKEN")

    if not token:
        print(
            "Warning: No HF token provided. Some models may require authentication.\n"
            "Set HF_TOKEN environment variable or pass --token."
        )

    print(f"Downloading model: {model_id}")
    print(f"Destination: {save_dir}")

    snapshot_download(
        repo_id=model_id,
        local_dir=save_dir,
        token=token,
        ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
    )

    print(f"\nModel downloaded successfully to: {save_dir}")
    print("Files:")
    for f in sorted(Path(save_dir).iterdir()):
        size_mb = f.stat().st_size / (1024 ** 2) if f.is_file() else 0
        print(f"  {f.name:<50} {size_mb:>8.1f} MB")


if __name__ == "__main__":
    main()
