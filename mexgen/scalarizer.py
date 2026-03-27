"""
scalarizer.py
=============
Converts textual LLM outputs into scalar similarity scores.
Implements two scalarizers from the MExGen paper:
  - BERTScoreScalarizer  (Section 3.2)
  - ROUGEScalarizer      (Section 3.2)

Both expose a single method:
    score(reference: str, hypothesis: str) -> float
"""

from __future__ import annotations
import evaluate
from bert_score import score as bert_score_fn


class BERTScoreScalarizer:
    """
    Computes BERTScore F1 between a reference and a hypothesis string.
    Used as the default scalarizer in MExGen.
    """

    def __init__(self, model_type: str = "distilbert-base-uncased", device: str = "cpu"):
        self.model_type = model_type
        self.device = device

    def score(self, reference: str, hypothesis: str) -> float:
        """
        Returns BERTScore F1 in [0, 1].
        Higher = more similar to reference.
        """
        if not hypothesis.strip():
            return 0.0
        _, _, F1 = bert_score_fn(
            [hypothesis],
            [reference],
            model_type=self.model_type,
            device=self.device,
            verbose=False,
        )
        return float(F1[0])


class ROUGEScalarizer:
    """
    Computes ROUGE-L F1 between a reference and a hypothesis string.
    Lighter alternative to BERTScore.
    """

    def __init__(self):
        self._rouge = evaluate.load("rouge")

    def score(self, reference: str, hypothesis: str) -> float:
        """
        Returns ROUGE-L F1 in [0, 1].
        """
        if not hypothesis.strip():
            return 0.0
        result = self._rouge.compute(
            predictions=[hypothesis],
            references=[reference],
            rouge_types=["rougeL"],
        )
        return float(result["rougeL"])


def get_scalarizer(name: str = "bertscore", **kwargs):
    """
    Factory: returns the requested scalarizer instance.
    name: 'bertscore' | 'rouge'
    """
    name = name.lower()
    if name == "bertscore":
        return BERTScoreScalarizer(**kwargs)
    if name == "rouge":
        return ROUGEScalarizer()
    raise ValueError(f"Unknown scalarizer '{name}'. Choose 'bertscore' or 'rouge'.")
