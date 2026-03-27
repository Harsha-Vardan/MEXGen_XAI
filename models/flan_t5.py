"""
flan_t5.py
==========
Lightweight wrapper around FLAN-T5 for context-grounded generation tasks.

FLAN-T5 is chosen as a reproducible, open-weight, instruction-tuned
encoder-decoder model. The paper evaluates on GPT-style decoder models,
but FLAN-T5 follows the same task formulation:
  - Summarization: "summarize: <context>"
  - QA:            "question: <query> context: <context>"

This wrapper is intentionally stateless — it exposes a single callable
suitable for passing to the MExGen explainers as model_fn(context, query).
"""

from __future__ import annotations
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

SUPPORTED_MODELS = {
    "small":  "google/flan-t5-small",
    "base":   "google/flan-t5-base",
    "large":  "google/flan-t5-large",
}


class FlanT5Model:
    """
    FLAN-T5 generative model wrapper.

    Parameters
    ----------
    size : 'small' | 'base' | 'large'
        Model variant. 'small' for quick testing, 'base' for replication.
    max_new_tokens : int
        Maximum tokens to generate.
    task : 'summarization' | 'qa'
        Determines the prompt template used.
    seed : int
        Fixed generation seed for reproducibility.
    """

    def __init__(
        self,
        size: str = "base",
        max_new_tokens: int = 128,
        task: str = "summarization",
        seed: int = 42,
        device: str = "cpu",
    ):
        model_name = SUPPORTED_MODELS[size]
        self.task = task
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.device = device

        print(f"[FlanT5] Loading {model_name} on {device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        print("[FlanT5] Model ready.")

    def _build_prompt(self, context: str, query: str) -> str:
        if self.task == "summarization":
            if context.strip():
                return f"summarize: {context.strip()}"
            return "summarize: (empty)"
        # QA
        if context.strip():
            return f"question: {query.strip()} context: {context.strip()}"
        return f"question: {query.strip()} context: (no context)"

    def generate(self, context: str, query: str = "") -> str:
        """
        Generate a response for the given context and optional query.
        This is the model_fn interface expected by MExGen explainers.
        """
        if not context.strip():
            return "(empty output)"

        prompt = self._build_prompt(context, query)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        torch.manual_seed(self.seed)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,      # greedy for reproducibility
                num_beams=4,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def __call__(self, context: str, query: str = "") -> str:
        """Makes the model directly callable as model_fn(context, query)."""
        return self.generate(context, query)
