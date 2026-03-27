"""
perturbation.py
===============
Handles text segmentation and perturbation at three granularity levels:
  - Paragraph  (coarse)
  - Sentence   (medium)
  - Word       (fine)

Each Segmenter splits text into a list of segments and can reconstruct
the full text with one segment masked out (Leave-One-Out perturbation).
"""

from __future__ import annotations
import re
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Segmenters
# ---------------------------------------------------------------------------

class ParagraphSegmenter:
    """Splits text on blank lines."""

    def segment(self, text: str) -> List[str]:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text)]
        return [p for p in paras if p]

    def reconstruct(self, segments: List[str], mask_idx: int) -> str:
        kept = [s for i, s in enumerate(segments) if i != mask_idx]
        return "\n\n".join(kept)


class SentenceSegmenter:
    """Splits text into sentences using simple regex."""

    def segment(self, text: str) -> List[str]:
        # Split on . ! ? followed by whitespace or end-of-string
        raw = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in raw if s.strip()]

    def reconstruct(self, segments: List[str], mask_idx: int) -> str:
        kept = [s for i, s in enumerate(segments) if i != mask_idx]
        return " ".join(kept)


class WordSegmenter:
    """Splits text into individual tokens (whitespace split)."""

    def segment(self, text: str) -> List[str]:
        return text.split()

    def reconstruct(self, segments: List[str], mask_idx: int) -> str:
        kept = [s for i, s in enumerate(segments) if i != mask_idx]
        return " ".join(kept)


def get_segmenter(level: str):
    """
    Factory for segmenters.
    level: 'paragraph' | 'sentence' | 'word'
    """
    level = level.lower()
    if level == "paragraph":
        return ParagraphSegmenter()
    if level == "sentence":
        return SentenceSegmenter()
    if level == "word":
        return WordSegmenter()
    raise ValueError(f"Unknown level '{level}'.")


# ---------------------------------------------------------------------------
# Perturbation helpers
# ---------------------------------------------------------------------------

def generate_loo_perturbations(
    text: str, level: str = "sentence"
) -> List[Tuple[int, str]]:
    """
    Leave-One-Out (LOO): remove one segment at a time.
    Returns list of (removed_index, perturbed_text).
    """
    seg = get_segmenter(level)
    segments = seg.segment(text)
    result = []
    for i in range(len(segments)):
        perturbed = seg.reconstruct(segments, i)
        result.append((i, perturbed))
    return result, segments


def generate_binary_mask_perturbations(
    segments: List[str],
    segmenter,
    n_samples: int,
    seed: int = 42,
) -> List[Tuple[List[int], str]]:
    """
    Used by C-LIME / L-SHAP.
    Generates n_samples random binary masks over segments.
    Returns list of (mask, perturbed_text).
    mask[i]=1 means segment i is KEPT, 0 means it is REMOVED.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    n = len(segments)
    results = []
    for _ in range(n_samples):
        mask = rng.integers(0, 2, size=n).tolist()
        # Always keep at least one segment
        if sum(mask) == 0:
            mask[rng.integers(0, n)] = 1
        kept = [s for s, m in zip(segments, mask) if m == 1]
        text = segmenter.reconstruct.__func__(segmenter, kept, -1) if False else \
               (" ".join(kept) if isinstance(segmenter, (SentenceSegmenter, WordSegmenter))
                else "\n\n".join(kept))
        results.append((mask, text))
    return results
