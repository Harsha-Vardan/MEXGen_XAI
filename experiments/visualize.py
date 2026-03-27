"""
visualize.py
============
Plotting utilities for MExGen explanation results.

Produces:
  1. Sentence importance bar chart  (per sample)
  2. Faithfulness vs. Cost scatter  (across samples / methods)
  3. AOPC perturbation curve        (per sample)
  4. Multi-level heatmap            (paragraph → sentence hierarchy)
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Dict, Optional

from mexgen.explainer import ExplanationResult
from mexgen.multilevel import MultiLevelResult


COLORS = {
    "LOO":    "#4C72B0",
    "C-LIME": "#DD8452",
    "L-SHAP": "#55A868",
    "multi":  "#C44E52",
}


def _save(fig, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved → {path}")


# ---------------------------------------------------------------------------
# 1. Sentence importance bar chart
# ---------------------------------------------------------------------------

def plot_importance(
    result: ExplanationResult,
    save_path: str = "assets/importance.png",
    max_chars: int = 60,
):
    """
    Horizontal bar chart of segment importance scores.
    Segments are ranked from most to least important (top to bottom).
    """
    n = len(result.segments)
    ranked_idx = sorted(range(n), key=lambda i: result.normalized_importance[i], reverse=True)

    labels = []
    for i in ranked_idx:
        label = result.segments[i][:max_chars].replace("\n", " ")
        if len(result.segments[i]) > max_chars:
            label += "…"
        labels.append(f"[{i}] {label}")

    values = [result.normalized_importance[i] for i in ranked_idx]
    color = COLORS.get(result.method, "#4C72B0")

    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.5)))
    bars = ax.barh(range(n), values, color=color, alpha=0.85)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized Importance")
    ax.set_title(
        f"{result.method} — {result.level}-level attribution\n"
        f"Faithfulness: {result.faithfulness:.4f} | Calls: {result.n_calls}"
    )
    ax.set_xlim(0, 1.05)
    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=7)

    fig.tight_layout()
    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 2. Faithfulness vs Cost scatter
# ---------------------------------------------------------------------------

def plot_faithfulness_vs_cost(
    all_metrics: List[Dict],
    save_path: str = "assets/faithfulness_vs_cost.png",
):
    """
    Scatter plot: x = cost (model calls), y = faithfulness.
    Each point is one (method, sample) pair.
    """
    from collections import defaultdict
    by_method = defaultdict(lambda: {"cost": [], "faithfulness": []})

    for m in all_metrics:
        method = m.get("method", "unknown")
        by_method[method]["cost"].append(m["cost"])
        by_method[method]["faithfulness"].append(m["faithfulness"])

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, data in by_method.items():
        color = COLORS.get(method, "gray")
        ax.scatter(
            data["cost"], data["faithfulness"],
            label=method, color=color, alpha=0.7, s=60, edgecolors="white", linewidths=0.5,
        )
        # Mean point
        ax.scatter(
            np.mean(data["cost"]), np.mean(data["faithfulness"]),
            color=color, marker="D", s=120, zorder=5, edgecolors="black", linewidths=1,
        )

    ax.set_xlabel("Cost (model calls)")
    ax.set_ylabel("Faithfulness")
    ax.set_title("Faithfulness vs. Inference Cost")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 3. AOPC perturbation curve
# ---------------------------------------------------------------------------

def plot_aopc_curve(
    result: ExplanationResult,
    model_fn,
    scalarizer,
    save_path: str = "assets/aopc_curve.png",
):
    """
    Plots the output similarity as segments are progressively removed
    in order of importance (most important first).
    """
    n = len(result.segments)
    ranked_idx = sorted(range(n), key=lambda i: result.importance[i], reverse=True)

    sims = []
    removed = set()
    for idx in ranked_idx:
        removed.add(idx)
        remaining = [s for i, s in enumerate(result.segments) if i not in removed]
        ctx = " ".join(remaining)
        out = model_fn(ctx, "")
        sim = scalarizer.score(result.reference_output, out)
        sims.append(sim)

    drops = [1.0 - s for s in sims]
    color = COLORS.get(result.method, "#4C72B0")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(range(1, n + 1), sims, marker="o", color=color, markersize=4)
    axes[0].set_xlabel("Segments removed (ranked by importance)")
    axes[0].set_ylabel("Output Similarity")
    axes[0].set_title("Output Similarity as Context is Reduced")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.3)

    axes[1].bar(range(1, n + 1), drops, color=color, alpha=0.8)
    axes[1].axhline(np.mean(drops), color="red", linestyle="--",
                    label=f"AOPC = {np.mean(drops):.4f}")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Similarity Drop")
    axes[1].set_title("Per-Step Similarity Drop (AOPC curve)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"{result.method} | AOPC = {np.mean(drops):.4f}")
    fig.tight_layout()
    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 4. Multi-level heatmap
# ---------------------------------------------------------------------------

def plot_multilevel_heatmap(
    ml_result: MultiLevelResult,
    save_path: str = "assets/multilevel_heatmap.png",
    max_chars: int = 55,
):
    """
    Two-panel heatmap showing paragraph and sentence importance side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Panel 1: Paragraph importance ---
    para_labels = [
        p[:max_chars].replace("\n", " ") + ("…" if len(p) > max_chars else "")
        for p in ml_result.paragraphs
    ]
    para_imp = np.array(ml_result.paragraph_importance)
    if para_imp.max() > 0:
        para_imp = para_imp / para_imp.max()

    ax = axes[0]
    im = ax.imshow(para_imp.reshape(-1, 1), cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_yticks(range(len(para_labels)))
    ax.set_yticklabels(para_labels, fontsize=7)
    ax.set_xticks([])
    ax.set_title("Paragraph-level importance")
    plt.colorbar(im, ax=ax, fraction=0.05)

    # --- Panel 2: Sentence importance ---
    if ml_result.sentences:
        sent_labels = [
            s[:max_chars].replace("\n", " ") + ("…" if len(s) > max_chars else "")
            for s in ml_result.sentences
        ]
        sent_imp = np.array(ml_result.sentence_importance)
        if sent_imp.max() > 0:
            sent_imp = sent_imp / sent_imp.max()

        im2 = axes[1].imshow(sent_imp.reshape(-1, 1), cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
        axes[1].set_yticks(range(len(sent_labels)))
        axes[1].set_yticklabels(sent_labels, fontsize=7)
        axes[1].set_xticks([])
        axes[1].set_title("Sentence-level importance\n(top paragraphs only)")
        plt.colorbar(im2, ax=axes[1], fraction=0.05)

        # Efficiency annotation
        ratio = ml_result.efficiency_ratio()
        axes[1].set_xlabel(
            f"Calls: {ml_result.total_calls} vs flat: {ml_result.flat_sentence_calls} "
            f"({ratio*100:.0f}% reduction)",
            fontsize=8,
        )
    else:
        axes[1].text(0.5, 0.5, "No sentence data", ha="center", va="center")
        axes[1].set_title("Sentence-level importance")

    fig.suptitle(
        f"MExGen Multi-Level — {ml_result.method.upper()}\n"
        f"Total calls: {ml_result.total_calls}",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, save_path)


# ---------------------------------------------------------------------------
# 5. Method comparison bar chart
# ---------------------------------------------------------------------------

def plot_method_comparison(
    aggregated: Dict[str, Dict],
    save_path: str = "assets/method_comparison.png",
):
    """
    Bar chart comparing faithfulness and cost across methods.
    aggregated: {method_name: {faithfulness_mean, cost_mean, ...}}
    """
    methods = list(aggregated.keys())
    faith_means = [aggregated[m].get("faithfulness_mean", 0) for m in methods]
    faith_stds  = [aggregated[m].get("faithfulness_std", 0) for m in methods]
    cost_means  = [aggregated[m].get("cost_mean", 0) for m in methods]

    colors = [COLORS.get(m, "steelblue") for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(methods, faith_means, yerr=faith_stds, color=colors,
                alpha=0.85, capsize=5, edgecolor="white")
    axes[0].set_ylabel("Faithfulness (mean ± std)")
    axes[0].set_title("Faithfulness by Method")
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(axis="y", alpha=0.3)
    for i, (v, e) in enumerate(zip(faith_means, faith_stds)):
        axes[0].text(i, v + e + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    axes[1].bar(methods, cost_means, color=colors, alpha=0.85, edgecolor="white")
    axes[1].set_ylabel("Avg. model calls")
    axes[1].set_title("Inference Cost by Method")
    axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(cost_means):
        axes[1].text(i, v + 0.2, f"{v:.1f}", ha="center", fontsize=9)

    fig.tight_layout()
    _save(fig, save_path)
