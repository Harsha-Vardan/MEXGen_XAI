"""
evaluation.py
=============
Evaluation metrics for MExGen explanations:

  1. Faithfulness  – How much does the output change when the top-attributed
                     segment is removed? (Higher = better attribution)

  2. Cost          – Number of model forward calls to produce the explanation.
                     MExGen targets O(N) vs brute-force O(2^N).

  3. Comprehensiveness – Average importance of top-K segments.

  4. AOPC (Area Over the Perturbation Curve) – standard faithfulness metric.
"""

from __future__ import annotations
import numpy as np
from typing import List, Callable

from mexgen.explainer import ExplanationResult
from mexgen.multilevel import MultiLevelResult


def faithfulness(
    result: ExplanationResult,
    model_fn: Callable,
    scalarizer,
    top_k: int = 1,
) -> float:
    """
    Remove the top-K attributed segments from the context and measure
    how much the output changes.

    faithfulness = 1 - similarity(original_output, output_without_top_k)

    Range: [0, 1]. Higher = attribution is more faithful.
    """
    if not result.segments:
        return 0.0

    ranked = sorted(
        enumerate(result.importance), key=lambda x: x[1], reverse=True
    )
    top_indices = {i for i, _ in ranked[:top_k]}
    remaining = [
        s for i, s in enumerate(result.segments) if i not in top_indices
    ]
    reduced_ctx = " ".join(remaining)

    if not reduced_ctx.strip():
        return 1.0  # Removing everything causes maximal change

    reduced_out = model_fn(reduced_ctx, "")
    return 1.0 - scalarizer.score(result.reference_output, reduced_out)


def cost(result: ExplanationResult) -> int:
    """Number of model calls used. Lower is better."""
    return result.n_calls


def comprehensiveness(result: ExplanationResult, top_k: int = 3) -> float:
    """
    Mean importance score of the top-K segments.
    Measures how concentrated the attribution is on a few segments.
    Range: [0, 1] (after normalization). Higher = more concentrated.
    """
    if not result.normalized_importance:
        return 0.0
    ranked = sorted(result.normalized_importance, reverse=True)
    return float(np.mean(ranked[:top_k]))


def aopc(
    result: ExplanationResult,
    model_fn: Callable,
    scalarizer,
) -> float:
    """
    Area Over the Perturbation Curve (AOPC).
    Iteratively remove segments in order of importance and track
    the running average similarity drop.

    AOPC = (1/N) * sum_k [ f(original) - f(original without top-k) ]
    where f is the scalarizer score. Higher AOPC = better attribution.
    """
    n = len(result.segments)
    if n == 0:
        return 0.0

    ranked_idx = sorted(range(n), key=lambda i: result.importance[i], reverse=True)
    drops = []
    removed = set()

    for idx in ranked_idx:
        removed.add(idx)
        remaining = [s for i, s in enumerate(result.segments) if i not in removed]
        ctx = " ".join(remaining)
        out = model_fn(ctx, "")
        sim = scalarizer.score(result.reference_output, out)
        drops.append(1.0 - sim)

    return float(np.mean(drops)) if drops else 0.0


def evaluate_result(
    result: ExplanationResult,
    model_fn: Callable,
    scalarizer,
    compute_aopc: bool = False,
) -> dict:
    """
    Compute all metrics for a single ExplanationResult.
    Returns a dict with keys: faithfulness, cost, comprehensiveness, aopc (optional).
    """
    metrics = {
        "method": result.method,
        "level": result.level,
        "faithfulness": faithfulness(result, model_fn, scalarizer),
        "cost": cost(result),
        "comprehensiveness": comprehensiveness(result),
    }
    if compute_aopc:
        metrics["aopc"] = aopc(result, model_fn, scalarizer)
    return metrics


def aggregate_metrics(all_metrics: List[dict]) -> dict:
    """
    Aggregate per-sample metrics into mean ± std across the dataset.
    """
    keys = ["faithfulness", "cost", "comprehensiveness"]
    agg = {}
    for k in keys:
        vals = [m[k] for m in all_metrics if k in m]
        if vals:
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
    return agg
