"""
data_loader.py
==============
Loads and preprocesses evaluation datasets used in the MExGen paper:
  - XSUM          (summarization)
  - CNN/DailyMail (summarization)
  - SQuAD v1.1    (extractive QA)

Each loader returns a list of dicts with keys:
  - context   : str  (the input document / passage)
  - query     : str  (question for QA; empty for summarization)
  - reference : str  (gold summary or answer)
  - id        : str  (dataset-specific ID)
"""

from __future__ import annotations
from datasets import load_dataset
from typing import List, Dict


def load_xsum(n_samples: int = 50, seed: int = 42) -> List[Dict]:
    """
    Load XSUM validation split.
    XSUM: BBC news articles with one-sentence gold summaries.
    """
    ds = load_dataset("EdinburghNLP/xsum", split="validation", trust_remote_code=True)
    ds = ds.shuffle(seed=seed).select(range(n_samples))
    return [
        {
            "id": row["id"],
            "context": row["document"],
            "query": "",
            "reference": row["summary"],
            "dataset": "xsum",
        }
        for row in ds
    ]


def load_cnn_dailymail(n_samples: int = 50, seed: int = 42) -> List[Dict]:
    """
    Load CNN/DailyMail validation split.
    Uses the 3.0.0 version as in the original paper.
    """
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="validation", trust_remote_code=True)
    ds = ds.shuffle(seed=seed).select(range(n_samples))
    return [
        {
            "id": row["id"],
            "context": row["article"],
            "query": "",
            "reference": row["highlights"],
            "dataset": "cnn_dailymail",
        }
        for row in ds
    ]


def load_squad(n_samples: int = 50, seed: int = 42) -> List[Dict]:
    """
    Load SQuAD v1.1 validation split.
    Each sample contains a passage (context) and a question (query).
    """
    ds = load_dataset("rajpurkar/squad", split="validation", trust_remote_code=True)
    ds = ds.shuffle(seed=seed).select(range(n_samples))
    return [
        {
            "id": row["id"],
            "context": row["context"],
            "query": row["question"],
            "reference": row["answers"]["text"][0] if row["answers"]["text"] else "",
            "dataset": "squad",
        }
        for row in ds
    ]


def load_dataset_by_name(name: str, n_samples: int = 50, seed: int = 42) -> List[Dict]:
    """
    Convenience factory.
    name: 'xsum' | 'cnn_dailymail' | 'squad'
    """
    name = name.lower()
    loaders = {
        "xsum": load_xsum,
        "cnn_dailymail": load_cnn_dailymail,
        "squad": load_squad,
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(loaders)}")
    return loaders[name](n_samples=n_samples, seed=seed)
