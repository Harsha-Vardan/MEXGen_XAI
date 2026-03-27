"""
run_experiments.py
==================
Main experiment script for Phase 2 replication.

Runs MExGen (C-LIME, L-SHAP, LOO) on:
  - XSUM          (summarization)
  - CNN/DailyMail (summarization)
  - SQuAD         (QA)

Produces:
  - results/metrics_<dataset>.json      per-sample metrics
  - results/aggregated.json             summary table (for comparison.md)
  - assets/*.png                        visualizations

Usage:
    python -m experiments.run_experiments --dataset xsum --n_samples 10 --model_size small

Random seed: 42 (fixed throughout for reproducibility)
"""

import argparse
import json
import os
import time
from typing import List, Dict

SEED = 42


def run_dataset(
    dataset_name: str,
    n_samples: int,
    model_size: str,
    methods: List[str],
    scalarizer_name: str,
    n_perturb: int,
    output_dir: str,
):
    import numpy as np
    from models.flan_t5 import FlanT5Model
    from mexgen.scalarizer import get_scalarizer
    from mexgen.explainer import LOOExplainer, CLIMEExplainer, LSHAPExplainer
    from mexgen.multilevel import MExGenPipeline
    from experiments.data_loader import load_dataset_by_name
    from experiments.evaluation import evaluate_result, aggregate_metrics
    from experiments.visualize import (
        plot_importance, plot_faithfulness_vs_cost, plot_method_comparison
    )

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name.upper()} | Model: flan-t5-{model_size}")
    print(f"Methods: {methods} | Scalarizer: {scalarizer_name}")
    print(f"Samples: {n_samples} | Perturbations: {n_perturb} | Seed: {SEED}")
    print(f"{'='*60}\n")

    # Load model + scalarizer
    task = "qa" if dataset_name == "squad" else "summarization"
    model = FlanT5Model(size=model_size, task=task, seed=SEED)
    scalarizer = get_scalarizer(scalarizer_name)

    # Load data
    data = load_dataset_by_name(dataset_name, n_samples=n_samples, seed=SEED)
    print(f"Loaded {len(data)} samples from {dataset_name}\n")

    all_metrics: Dict[str, List[dict]] = {m: [] for m in methods}
    per_sample_results = []

    for sample_idx, sample in enumerate(data):
        print(f"--- Sample {sample_idx + 1}/{len(data)} (id={sample['id']}) ---")
        context = sample["context"]
        query = sample["query"]

        sample_result = {"id": sample["id"], "methods": {}}

        for method_name in methods:
            print(f"  Running {method_name}...", end=" ", flush=True)
            t0 = time.time()

            if method_name == "LOO":
                explainer = LOOExplainer(level="sentence")
            elif method_name == "C-LIME":
                explainer = CLIMEExplainer(
                    level="sentence", n_samples=n_perturb, seed=SEED
                )
            elif method_name == "L-SHAP":
                explainer = LSHAPExplainer(
                    level="sentence", n_samples=n_perturb, seed=SEED
                )
            elif method_name == "MExGen-CLIME":
                pipeline = MExGenPipeline(
                    method="clime", top_k_para=2, top_k_sent=0,
                    n_samples=n_perturb, seed=SEED
                )
                ml_result = pipeline.explain(context, query, model, scalarizer)
                elapsed = time.time() - t0
                print(f"done in {elapsed:.1f}s | calls={ml_result.total_calls}")
                sample_result["methods"][method_name] = {
                    "total_calls": ml_result.total_calls,
                    "flat_calls": ml_result.flat_sentence_calls,
                    "top_sentences": ml_result.top_sentences(3),
                    "efficiency": ml_result.efficiency_ratio(),
                }
                # Use as ExplanationResult-compatible for plotting
                # (faithfulness computed separately via multilevel)
                all_metrics[method_name].append({
                    "method": method_name,
                    "faithfulness": 0.0,   # recomputed below
                    "cost": ml_result.total_calls,
                    "comprehensiveness": 0.0,
                })
                continue
            else:
                print(f"Unknown method {method_name}, skipping.")
                continue

            result = explainer.explain(context, query, model, scalarizer)
            elapsed = time.time() - t0
            print(f"done in {elapsed:.1f}s | faithfulness={result.faithfulness:.4f} | calls={result.n_calls}")

            metrics = evaluate_result(result, model, scalarizer, compute_aopc=False)
            all_metrics[method_name].append(metrics)

            sample_result["methods"][method_name] = {
                "faithfulness": result.faithfulness,
                "cost": result.n_calls,
                "top_3": result.top_k(3),
            }

            # Save plot for first sample only
            if sample_idx == 0:
                plot_importance(
                    result,
                    save_path=f"assets/{dataset_name}_{method_name}_importance.png",
                )

        per_sample_results.append(sample_result)

    # Aggregate
    aggregated = {}
    for method_name, metrics_list in all_metrics.items():
        if metrics_list:
            agg = aggregate_metrics(metrics_list)
            agg["method"] = method_name
            aggregated[method_name] = agg

    # Save JSON results
    metrics_path = os.path.join(output_dir, f"metrics_{dataset_name}.json")
    agg_path = os.path.join(output_dir, f"aggregated_{dataset_name}.json")

    with open(metrics_path, "w") as f:
        json.dump(per_sample_results, f, indent=2, default=str)
    with open(agg_path, "w") as f:
        json.dump(aggregated, f, indent=2)

    print(f"\n[Results saved to {output_dir}]")

    # Summary table
    print(f"\n{'METHOD':<15} {'FAITH (mean)':<15} {'FAITH (std)':<13} {'COST (mean)':<12}")
    print("-" * 60)
    for method_name, agg in aggregated.items():
        print(
            f"{method_name:<15} "
            f"{agg.get('faithfulness_mean', 0):<15.4f} "
            f"{agg.get('faithfulness_std', 0):<13.4f} "
            f"{agg.get('cost_mean', 0):<12.1f}"
        )

    # Comparison chart
    if aggregated:
        plot_method_comparison(
            aggregated,
            save_path=f"assets/{dataset_name}_method_comparison.png",
        )

    return aggregated


def main():
    parser = argparse.ArgumentParser(description="MExGen Phase 2 Replication")
    parser.add_argument("--dataset", default="xsum",
                        choices=["xsum", "cnn_dailymail", "squad", "all"])
    parser.add_argument("--n_samples", type=int, default=10,
                        help="Samples per dataset (use 50 for full replication)")
    parser.add_argument("--model_size", default="small",
                        choices=["small", "base", "large"])
    parser.add_argument("--methods", nargs="+",
                        default=["LOO", "C-LIME", "L-SHAP", "MExGen-CLIME"])
    parser.add_argument("--scalarizer", default="rouge",
                        choices=["bertscore", "rouge"])
    parser.add_argument("--n_perturb", type=int, default=30,
                        help="Perturbation samples for C-LIME / L-SHAP")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    datasets = (
        ["xsum", "cnn_dailymail", "squad"]
        if args.dataset == "all"
        else [args.dataset]
    )

    all_agg = {}
    for ds in datasets:
        agg = run_dataset(
            dataset_name=ds,
            n_samples=args.n_samples,
            model_size=args.model_size,
            methods=args.methods,
            scalarizer_name=args.scalarizer,
            n_perturb=args.n_perturb,
            output_dir=args.output_dir,
        )
        all_agg[ds] = agg

    # Save combined results
    with open(os.path.join(args.output_dir, "all_aggregated.json"), "w") as f:
        json.dump(all_agg, f, indent=2)


if __name__ == "__main__":
    main()
