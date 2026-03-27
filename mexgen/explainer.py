"""
explainer.py
============
Implements the three attribution methods from the MExGen paper:

  1. LOOExplainer   – Leave-One-Out baseline (not in paper, for reference)
  2. CLIMEExplainer – C-LIME: cosine-kernel-weighted linear regression over
                      binary perturbation masks (Section 4.1)
  3. LSHAPExplainer – L-SHAP: Kernel SHAP with linear-complexity sampling
                      (Section 4.2)

Each explainer exposes:
    explain(context, query, model_fn, scalarizer) -> ExplanationResult
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Callable, Optional

from mexgen.perturbation import (
    SentenceSegmenter,
    ParagraphSegmenter,
    WordSegmenter,
    generate_loo_perturbations,
    generate_binary_mask_perturbations,
    get_segmenter,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ExplanationResult:
    segments: List[str]
    importance: List[float]          # raw attribution scores
    normalized_importance: List[float]
    level: str
    method: str
    n_calls: int                     # number of model forward calls (= cost)
    faithfulness: float              # 1 - similarity when top segment removed
    reference_output: str

    def top_k(self, k: int = 3):
        """Return (segment, score) pairs for the k most important segments."""
        ranked = sorted(
            enumerate(self.importance), key=lambda x: x[1], reverse=True
        )
        return [(self.segments[i], self.importance[i]) for i, _ in ranked[:k]]

    def as_dict(self):
        return {
            "method": self.method,
            "level": self.level,
            "n_calls": self.n_calls,
            "faithfulness": self.faithfulness,
            "segments": self.segments,
            "importance": self.importance,
            "normalized_importance": self.normalized_importance,
        }


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _normalize(scores: List[float]) -> List[float]:
    arr = np.array(scores, dtype=float)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-9:
        return [1.0] * len(scores)
    return ((arr - mn) / (mx - mn)).tolist()


def _cosine_kernel(z: np.ndarray, sigma: float = 0.25) -> float:
    """Cosine similarity kernel used in LIME."""
    norm = np.linalg.norm(z)
    if norm == 0:
        return 0.0
    cos = np.dot(z, np.ones_like(z)) / (norm * np.sqrt(len(z)))
    return float(np.exp(-((1 - cos) ** 2) / (2 * sigma ** 2)))


def _shap_kernel(mask: np.ndarray) -> float:
    """SHAP Kernel weight: (M-1) / (C(M,|z|) * |z| * (M - |z|))."""
    M = len(mask)
    z = int(mask.sum())
    if z == 0 or z == M:
        return 1e6  # large weight for boundary coalitions
    from math import comb
    return (M - 1) / (comb(M, z) * z * (M - z))


# ---------------------------------------------------------------------------
# LOO (Leave-One-Out) – baseline
# ---------------------------------------------------------------------------

class LOOExplainer:
    """
    Simple LOO baseline: remove one segment at a time, measure similarity drop.
    importance_i = 1 - similarity(original, output_without_segment_i)
    Cost: O(N) model calls where N = number of segments.
    """

    def __init__(self, level: str = "sentence"):
        self.level = level

    def explain(
        self,
        context: str,
        query: str,
        model_fn: Callable[[str, str], str],
        scalarizer,
    ) -> ExplanationResult:
        original_output = model_fn(context, query)
        perturbations, segments = generate_loo_perturbations(context, self.level)
        n = len(segments)

        similarities = []
        for _, perturbed_ctx in perturbations:
            if not perturbed_ctx.strip():
                similarities.append(0.0)
            else:
                out = model_fn(perturbed_ctx, query)
                sim = scalarizer.score(original_output, out)
                similarities.append(sim)

        # importance = how much the output changes when segment is removed
        importance = [1.0 - s for s in similarities]

        # faithfulness: drop when top segment is removed
        top_idx = int(np.argmax(importance))
        faithfulness = importance[top_idx]

        return ExplanationResult(
            segments=segments,
            importance=importance,
            normalized_importance=_normalize(importance),
            level=self.level,
            method="LOO",
            n_calls=1 + n,
            faithfulness=faithfulness,
            reference_output=original_output,
        )


# ---------------------------------------------------------------------------
# C-LIME
# ---------------------------------------------------------------------------

class CLIMEExplainer:
    """
    C-LIME: Cosine-kernel-weighted LIME adapted for generative models.
    Fits a weighted linear regression over random binary masks.
    Cost: O(n_samples) model calls — linear in n_samples, independent of N.

    Algorithm (Section 4.1 of MExGen):
      1. Sample n_samples binary masks z ∈ {0,1}^N
      2. For each mask, reconstruct perturbed context and call model_fn
      3. Compute similarity score f(z) using scalarizer
      4. Fit weighted linear regression: f(z) ≈ w · z
         with weight = cosine_kernel(z)
      5. Coefficients w are segment importance scores
    """

    def __init__(
        self,
        level: str = "sentence",
        n_samples: int = 50,
        seed: int = 42,
    ):
        self.level = level
        self.n_samples = n_samples
        self.seed = seed

    def explain(
        self,
        context: str,
        query: str,
        model_fn: Callable[[str, str], str],
        scalarizer,
    ) -> ExplanationResult:
        from sklearn.linear_model import Ridge

        segmenter = get_segmenter(self.level)
        segments = segmenter.segment(context)
        N = len(segments)

        # Fallback to LOO if very few segments
        if N <= 3:
            return LOOExplainer(self.level).explain(context, query, model_fn, scalarizer)

        original_output = model_fn(context, query)

        # Generate binary mask perturbations
        perturbations = generate_binary_mask_perturbations(
            segments, segmenter, self.n_samples, self.seed
        )

        masks, similarities, weights = [], [], []
        for mask, perturbed_text in perturbations:
            if not perturbed_text.strip():
                continue
            out = model_fn(perturbed_text, query)
            sim = scalarizer.score(original_output, out)
            w = _cosine_kernel(np.array(mask))
            masks.append(mask)
            similarities.append(sim)
            weights.append(w)

        X = np.array(masks)
        y = np.array(similarities)
        W = np.array(weights)

        model = Ridge(alpha=1.0)
        model.fit(X, y, sample_weight=W)
        importance = model.coef_.tolist()

        # faithfulness: evaluate with top segment removed
        top_idx = int(np.argmax(importance))
        mask_top = [1] * N
        mask_top[top_idx] = 0
        kept = [s for s, m in zip(segments, mask_top) if m == 1]
        perturbed_top = " ".join(kept)
        top_out = model_fn(perturbed_top, query)
        faithfulness = 1.0 - scalarizer.score(original_output, top_out)

        return ExplanationResult(
            segments=segments,
            importance=importance,
            normalized_importance=_normalize(importance),
            level=self.level,
            method="C-LIME",
            n_calls=1 + len(masks) + 1,
            faithfulness=faithfulness,
            reference_output=original_output,
        )


# ---------------------------------------------------------------------------
# L-SHAP (Kernel SHAP with linear sampling)
# ---------------------------------------------------------------------------

class LSHAPExplainer:
    """
    L-SHAP: Linear-complexity Kernel SHAP for generative models.
    Uses SHAP kernel weighting instead of cosine kernel.
    Cost: O(n_samples) model calls — linear, not exponential.

    Algorithm (Section 4.2 of MExGen):
      1. Sample n_samples coalition masks z ∈ {0,1}^N
      2. Compute SHAP kernel weight for each coalition
      3. Evaluate model on each perturbed input
      4. Solve weighted least-squares to get Shapley value approximations
    """

    def __init__(
        self,
        level: str = "sentence",
        n_samples: int = 50,
        seed: int = 42,
    ):
        self.level = level
        self.n_samples = n_samples
        self.seed = seed

    def explain(
        self,
        context: str,
        query: str,
        model_fn: Callable[[str, str], str],
        scalarizer,
    ) -> ExplanationResult:
        segmenter = get_segmenter(self.level)
        segments = segmenter.segment(context)
        N = len(segments)

        if N <= 3:
            return LOOExplainer(self.level).explain(context, query, model_fn, scalarizer)

        original_output = model_fn(context, query)
        empty_output = model_fn("", query) if False else ""
        # Use null coalition baseline
        null_sim = 0.0

        perturbations = generate_binary_mask_perturbations(
            segments, segmenter, self.n_samples, self.seed
        )

        masks, f_vals, weights = [], [], []
        for mask, perturbed_text in perturbations:
            if not perturbed_text.strip():
                continue
            out = model_fn(perturbed_text, query)
            sim = scalarizer.score(original_output, out)
            w = _shap_kernel(np.array(mask))
            masks.append(mask)
            f_vals.append(sim - null_sim)
            weights.append(w)

        X = np.array(masks)
        y = np.array(f_vals)
        W = np.diag(weights)

        # Weighted least squares: phi = (X^T W X)^{-1} X^T W y
        try:
            XtW = X.T @ W
            phi = np.linalg.lstsq(XtW @ X, XtW @ y, rcond=None)[0]
        except np.linalg.LinAlgError:
            phi = np.zeros(N)

        importance = phi.tolist()

        top_idx = int(np.argmax(importance))
        mask_top = [1] * N
        mask_top[top_idx] = 0
        kept = [s for s, m in zip(segments, mask_top) if m == 1]
        top_out = model_fn(" ".join(kept), query)
        faithfulness = 1.0 - scalarizer.score(original_output, top_out)

        return ExplanationResult(
            segments=segments,
            importance=importance,
            normalized_importance=_normalize(importance),
            level=self.level,
            method="L-SHAP",
            n_calls=1 + len(masks) + 1,
            faithfulness=faithfulness,
            reference_output=original_output,
        )
