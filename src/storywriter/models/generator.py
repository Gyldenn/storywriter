"""
StoryGenerator — wrapper around Mistral 7B (with optional LoRA adapter)
for generating Shakespeare-style text.

    generator = StoryGenerator.from_pretrained(
        base_model_path="outputs/models/mistral-7b-instruct-v0.3",
        lora_adapter_path="outputs/models/mistral-lora-adapter",  # optional
        load_in_4bit=True,
    )
    story = generator.generate("A tale of jealousy and redemption")
    print(story)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ─── Default generation prompt ────────────────────────────────────────────────

BASIC_PROMPT = (
    "Write a single paragraph in Shakespeare's style about the following concept:\n"
)

PROFESSIONAL_PROMPT = (
    "You are a scholar of Elizabethan literature. Write a passage in the authentic "
    "style of William Shakespeare. Use archaic pronouns (thee, thou, thy, thine), "
    "iambic rhythms, rich metaphors, and early modern English vocabulary. "
    "The passage should explore the following concept:\n"
)


class StoryGenerator:
    """Generates Shakespeare-style text using Mistral 7B (base or LoRA-tuned).

    Parameters
    ----------
    model : AutoModelForCausalLM
    tokenizer : AutoTokenizer
    device : str
        e.g. ``"cuda"`` or ``"cpu"``
    """

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    # ── Factory ──────────────────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls,
        base_model_path: str,
        lora_adapter_path: Optional[str] = None,
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ) -> "StoryGenerator":
        """Load a generator from local or Hub model paths.

        Parameters
        ----------
        base_model_path : str
            Path or Hugging Face Hub ID for the base Mistral 7B model.
        lora_adapter_path : str, optional
            Path to a saved PEFT LoRA adapter. When provided, the adapter is
            merged on top of the base model.
        load_in_4bit : bool
            Whether to quantize the model to 4-bit precision (saves VRAM).
        device_map : str
            Passed directly to ``AutoModelForCausalLM.from_pretrained``.

        Returns
        -------
        StoryGenerator
        """
        bnb_config = None
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            quantization_config=bnb_config,
            device_map=device_map,
        )

        if lora_adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, lora_adapter_path)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(model=model, tokenizer=tokenizer, device=device)

    # ── Inference ─────────────────────────────────────────────────────────────

    def generate(
        self,
        concept: str,
        prompt_style: str = "professional",
        max_new_tokens: int = 700,
        temperature: float = 0.9,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> str:
        """Generate a Shakespeare-style passage given a concept.

        Parameters
        ----------
        concept : str
            The thematic concept or story seed (e.g. "betrayal and forgiveness").
        prompt_style : str
            Either ``"basic"`` or ``"professional"`` (see module-level constants).
        max_new_tokens : int
            Maximum number of tokens to generate.
        temperature : float
            Sampling temperature (higher = more creative).
        top_p : float
            Nucleus sampling probability.
        repetition_penalty : float
            Penalizes repeated tokens (> 1.0 reduces repetition).

        Returns
        -------
        str
            Generated text with the prompt prefix stripped.
        """
        prompt_prefix = PROFESSIONAL_PROMPT if prompt_style == "professional" else BASIC_PROMPT
        full_prompt = prompt_prefix + concept

        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=True,
            )

        # Decode only the newly generated tokens (exclude the prompt)
        generated_ids = output_ids[0][prompt_len:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def batch_generate(
        self,
        concepts: list[str],
        prompt_style: str = "professional",
        **generate_kwargs,
    ) -> list[str]:
        """Generate stories for a list of concepts sequentially.

        Parameters
        ----------
        concepts : list[str]
            Story concepts to generate.
        prompt_style : str
            See :meth:`generate`.
        **generate_kwargs
            Additional keyword arguments forwarded to :meth:`generate`.

        Returns
        -------
        list[str]
            One generated story per concept.
        """
        return [
            self.generate(concept, prompt_style=prompt_style, **generate_kwargs)
            for concept in concepts
        ]
