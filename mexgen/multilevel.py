"""
multilevel.py
=============
MExGen Multi-Level Hierarchical Refinement (Section 3.3 of the paper).

Core idea (binary-search-like strategy):
  1. Attribute importance at coarse level (paragraphs)
  2. Select top-K most important coarse segments
  3. For each selected coarse segment, attribute at finer level (sentences)
  4. Optionally zoom into word level for top sentences

This drastically cuts inference cost vs. flat sentence/word-level attribution
over the entire context. Instead of O(N_words) calls, we do:
  O(N_para) + O(N_sent_in_top_paras) + O(N_words_in_top_sents)

The MExGenPipeline class orchestrates the full multi-level flow.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Callable, Optional, Tuple

from mexgen.perturbation import (
    ParagraphSegmenter,
    SentenceSegmenter,
    WordSegmenter,
)
from mexgen.explainer import (
    CLIMEExplainer,
    LSHAPExplainer,
    LOOExplainer,
    ExplanationResult,
    _normalize,
)


@dataclass
class MultiLevelResult:
    """Aggregated result from the full multi-level pipeline."""
    method: str
    reference_output: str

    # Coarse level
    paragraphs: List[str] = field(default_factory=list)
    paragraph_importance: List[float] = field(default_factory=list)

    # Sentence level (only for top paragraphs)
    sentences: List[str] = field(default_factory=list)
    sentence_importance: List[float] = field(default_factory=list)
    sentence_paragraph_idx: List[int] = field(default_factory=list)

    # Word level (only for top sentences, optional)
    words: List[str] = field(default_factory=list)
    word_importance: List[float] = field(default_factory=list)

    # Cost tracking
    total_calls: int = 0
    flat_sentence_calls: int = 0   # hypothetical cost if we did flat sentence LOO

    def top_sentences(self, k: int = 5) -> List[Tuple[str, float]]:
        ranked = sorted(
            zip(self.sentences, self.sentence_importance),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]

    def efficiency_ratio(self) -> float:
        """Ratio of calls saved vs flat sentence-level LOO."""
        if self.flat_sentence_calls == 0:
            return 1.0
        return 1.0 - self.total_calls / self.flat_sentence_calls

    def faithfulness(self, model_fn, scalarizer) -> float:
        """
        Compute faithfulness by removing the single most important sentence
        and measuring the similarity drop.
        """
        if not self.sentences:
            return 0.0
        top_sent, _ = self.top_sentences(1)[0]
        # Reconstruct context without top sentence
        remaining = [s for s in self.sentences if s != top_sent]
        reduced_ctx = " ".join(remaining)
        reduced_out = model_fn(reduced_ctx, "")
        return 1.0 - scalarizer.score(self.reference_output, reduced_out)


class MExGenPipeline:
    """
    Full MExGen multi-level explanation pipeline.

    Parameters
    ----------
    method : 'clime' | 'lshap' | 'loo'
        Attribution method to use at each level.
    top_k_para : int
        Number of top paragraphs to zoom into at sentence level.
    top_k_sent : int
        Number of top sentences to zoom into at word level (0 = skip word level).
    n_samples : int
        Perturbation samples per level for C-LIME / L-SHAP.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        method: str = "clime",
        top_k_para: int = 2,
        top_k_sent: int = 0,
        n_samples: int = 50,
        seed: int = 42,
    ):
        self.method = method.lower()
        self.top_k_para = top_k_para
        self.top_k_sent = top_k_sent
        self.n_samples = n_samples
        self.seed = seed

    def _get_explainer(self, level: str):
        if self.method == "clime":
            return CLIMEExplainer(level=level, n_samples=self.n_samples, seed=self.seed)
        if self.method == "lshap":
            return LSHAPExplainer(level=level, n_samples=self.n_samples, seed=self.seed)
        return LOOExplainer(level=level)

    def explain(
        self,
        context: str,
        query: str,
        model_fn: Callable[[str, str], str],
        scalarizer,
    ) -> MultiLevelResult:
        result = MultiLevelResult(method=self.method, reference_output="")
        total_calls = 0

        # ----------------------------------------------------------------
        # Level 1: Paragraph
        # ----------------------------------------------------------------
        para_seg = ParagraphSegmenter()
        paragraphs = para_seg.segment(context)

        if len(paragraphs) < 2:
            # Only one paragraph — skip coarse level, go straight to sentence
            paragraphs = [context]

        para_explainer = self._get_explainer("paragraph")
        para_result: ExplanationResult = para_explainer.explain(
            context, query, model_fn, scalarizer
        )
        result.reference_output = para_result.reference_output
        result.paragraphs = para_result.segments
        result.paragraph_importance = para_result.importance
        total_calls += para_result.n_calls

        # Compute hypothetical flat cost (sentence LOO over entire context)
        sent_seg = SentenceSegmenter()
        all_sentences = sent_seg.segment(context)
        result.flat_sentence_calls = 1 + len(all_sentences)

        # ----------------------------------------------------------------
        # Level 2: Sentence (only for top-K paragraphs)
        # ----------------------------------------------------------------
        ranked_para_idx = sorted(
            range(len(result.paragraphs)),
            key=lambda i: result.paragraph_importance[i],
            reverse=True,
        )
        top_para_idx = ranked_para_idx[: self.top_k_para]

        all_sents, all_sent_imp, all_sent_para_idx = [], [], []

        for pidx in top_para_idx:
            para_text = result.paragraphs[pidx]
            sents = sent_seg.segment(para_text)

            if len(sents) < 2:
                # Single-sentence paragraph: inherit paragraph importance
                all_sents.append(para_text)
                all_sent_imp.append(result.paragraph_importance[pidx])
                all_sent_para_idx.append(pidx)
                continue

            sent_explainer = self._get_explainer("sentence")
            sent_result: ExplanationResult = sent_explainer.explain(
                para_text, query, model_fn, scalarizer
            )
            total_calls += sent_result.n_calls
            all_sents.extend(sent_result.segments)
            all_sent_imp.extend(sent_result.importance)
            all_sent_para_idx.extend([pidx] * len(sent_result.segments))

        result.sentences = all_sents
        result.sentence_importance = all_sent_imp
        result.sentence_paragraph_idx = all_sent_para_idx

        # ----------------------------------------------------------------
        # Level 3: Word (only for top-K sentences, optional)
        # ----------------------------------------------------------------
        if self.top_k_sent > 0 and all_sents:
            ranked_sent_idx = sorted(
                range(len(all_sents)),
                key=lambda i: all_sent_imp[i],
                reverse=True,
            )
            top_sent_idx = ranked_sent_idx[: self.top_k_sent]

            all_words, all_word_imp = [], []
            word_explainer = self._get_explainer("word")

            for sidx in top_sent_idx:
                sent_text = all_sents[sidx]
                word_result: ExplanationResult = word_explainer.explain(
                    sent_text, query, model_fn, scalarizer
                )
                total_calls += word_result.n_calls
                all_words.extend(word_result.segments)
                all_word_imp.extend(word_result.importance)

            result.words = all_words
            result.word_importance = all_word_imp

        result.total_calls = total_calls
        return result
