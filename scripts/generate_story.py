#!/usr/bin/env python3
"""
generate_story.py — generate a Shakespeare-style story from the command line.

    python scripts/generate_story.py --concept "A tale of jealousy and revenge"
    python scripts/generate_story.py --concept "Love and betrayal" --prompt-style basic
    python scripts/generate_story.py --concept "The fall of a king" --max-tokens 500
"""

import argparse
import sys
from pathlib import Path

# Make src/ importable when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from storywriter.models.generator import StoryGenerator
from storywriter.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Shakespeare-style story passage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--concept",
        type=str,
        default="A tale of love and ambition set in the court of a great kingdom",
        help="Thematic concept or story seed for the generator.",
    )
    parser.add_argument(
        "--prompt-style",
        choices=["basic", "professional"],
        default="professional",
        help="Prompt style: 'basic' uses a short instruction, 'professional' uses a detailed stylistic prompt.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Path to the base Mistral model (overrides config).",
    )
    parser.add_argument(
        "--lora-adapter",
        type=str,
        default=None,
        help="Path to the LoRA adapter (overrides config). Leave empty for base model.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate (overrides config).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (overrides config).",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization (requires more VRAM).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (auto-detected if not specified).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    gen_cfg = cfg["generator"]
    inf_cfg = gen_cfg["inference"]

    base_model = args.base_model or cfg["paths"]["models"]["base_model"]
    lora_adapter = args.lora_adapter or cfg["paths"]["models"]["lora_adapter"]
    max_new_tokens = args.max_tokens or inf_cfg["max_new_tokens"]
    temperature = args.temperature or inf_cfg["temperature"]

    print(f"\nLoading generator model from: {base_model}")
    if lora_adapter:
        print(f"LoRA adapter: {lora_adapter}")

    generator = StoryGenerator.from_pretrained(
        base_model_path=base_model,
        lora_adapter_path=lora_adapter if Path(lora_adapter).exists() else None,
        load_in_4bit=not args.no_4bit,
    )

    print(f"\nConcept: {args.concept}")
    print(f"Prompt style: {args.prompt_style}")
    print("\n" + "─" * 60)
    print("Generating...\n")

    story = generator.generate(
        concept=args.concept,
        prompt_style=args.prompt_style,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=inf_cfg["top_p"],
        repetition_penalty=inf_cfg["repetition_penalty"],
    )

    print(story)
    print("\n" + "─" * 60)


if __name__ == "__main__":
    main()
