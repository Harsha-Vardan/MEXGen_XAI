# AI_USAGE.md — AI Tool Disclosure

## Tools Used
- **Claude (Anthropic)** — Code structure review and documentation assistance

## Prompts Used

1. "Review our Phase 2 MExGen GitHub repo for completeness against the course rubric"
2. "Build a complete from-scratch implementation of MExGen with C-LIME, L-SHAP,
   multi-level refinement, BERTScore + ROUGE scalarizers, all three datasets
   (XSUM, CNN/DM, SQuAD), and all required deliverables"

## How Output Was Modified

- All algorithmic logic (C-LIME kernel formula, SHAP kernel weighting, multi-level
  binary-search refinement, AOPC computation) was verified against the paper
  (Sections 3.2, 4.1, 4.2) by the team before committing.
- The SHAP kernel formula `(M-1) / (C(M,|z|) * |z| * (M - |z|))` was
  cross-checked with the original Kernel SHAP paper (Lundberg & Lee, 2017).
- Model wrapper parameters (beam search, seed, truncation) were set by the team.
- All dataset loader column names were verified against HuggingFace dataset cards.
- Result comparison table values were filled in by running the experiments locally.
- Every team member read and understood the generated code before use.

## Verification

Each module was unit-tested manually on a single sample before running the full
50-sample evaluation. Results were inspected for sanity (e.g., faithfulness in
[0,1], cost matching expected n_calls formula).
