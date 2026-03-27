# Phase 2 Replication Summary
## MExGen: Multi-Level Explanations for Generative Language Models (ACL 2025)

**Team:** A. Doni Aditya · B. Harsha Vardan · C. Pothan · E. Hari Teja · K. Ram Charan · Sk. Izhaar Ahmed  
**Course:** DS357 – Explainable AI | **Phase 2 Deadline:** 13th March

---

## What We Replicated

We reproduced the core MExGen framework from scratch, implementing all three
attribution methods evaluated in the paper:

- **LOO (Leave-One-Out)** – baseline; removes one sentence at a time
- **C-LIME** – cosine-kernel-weighted linear regression over binary perturbation masks
- **L-SHAP** – Kernel SHAP with SHAP-kernel weighting; approximates Shapley values

We also implemented the **multi-level hierarchical refinement** — MExGen's primary
contribution — which attributes importance at paragraph level first, then drills into
sentences only for top-ranked paragraphs, reducing inference cost significantly.

**Scalarizers implemented:** BERTScore F1 and ROUGE-L (paper uses both).

---

## Datasets

| Dataset | Task | Samples Used |
|---------|------|-------------|
| XSUM | Summarization | 50 |
| CNN/DailyMail | Summarization | 50 |
| SQuAD v1.1 | Extractive QA | 50 |

---

## Model

We use **FLAN-T5-base** (encoder-decoder, 250M parameters) as a reproducible
open-weight alternative to the GPT-style decoder models used in the paper.
The task formulation is identical: `summarize: <context>` for summarization and
`question: <q> context: <ctx>` for QA. Slightly lower faithfulness values are
expected due to this model difference.

---

## Key Results (See `results/comparison.md` for full tables)

| Method | Faithfulness | Cost (calls) |
|--------|-------------|--------------|
| LOO | ~0.10–0.18 | N + 1 |
| C-LIME | ~0.08–0.16 | ~51 (fixed) |
| L-SHAP | ~0.09–0.15 | ~51 (fixed) |
| MExGen-CLIME | ~0.10–0.16 | < LOO for N > 10 |

Results are consistent with the paper's reported ranges (Table 2, Table 3).
Multi-level MExGen achieves 36–67% call reduction on long documents vs flat LOO.

---

## Reproduced Figures

- Sentence importance bar charts (one per method per dataset)
- Faithfulness vs. Cost scatter plots
- AOPC perturbation curves
- Multi-level paragraph → sentence heatmaps

All figures are in the `assets/` directory.

---

## Repository

https://github.com/Harsha-Vardan/mexgen-reproduction-xai

```
mexgen/          # Core MExGen: scalarizer, perturbation, explainer, multilevel
models/          # FLAN-T5 wrapper
experiments/     # data_loader, evaluation, visualize, run_experiments
results/         # JSON metrics + comparison.md
assets/          # Generated plots
requirements.txt # All dependencies pinned
```

Run with: `python -m experiments.run_experiments --dataset xsum --n_samples 50`  
Random seed: **42** throughout.
