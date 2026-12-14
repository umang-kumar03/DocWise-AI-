"""Evaluation metrics (all deterministic unless stated otherwise).

Retrieval (binary relevance, per query, then macro-averaged):
  Precision@K = |relevant ∩ top-K| / K
  Recall@K    = |gold items covered by top-K| / |gold items|
  HitRate@K   = 1 if any relevant item in top-K else 0
  MRR         = 1 / rank of first relevant item (0 if none in the list)
  nDCG@K      = DCG@K / IDCG@K with DCG = Σ rel_i / log2(i + 1)

Answers:
  Exact Match / token F1  – SQuAD-style normalisation (lower-case, strip punctuation & articles)
  Numeric accuracy        – |pred - gold| <= rel_tol * |gold| (default 1%), percent/scale aware
  Relaxed accuracy        – ChartQA convention: 5% tolerance for numbers, exact match otherwise
LLM-as-judge metrics (faithfulness / relevance) live in judge.py and are reported separately.
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Iterable, Optional, Sequence


# ----------------------------------------------------------------------------- retrieval
def precision_at_k(rels: Sequence[int], k: int) -> float:
    return sum(rels[:k]) / k if k else 0.0


def hit_at_k(rels: Sequence[int], k: int) -> float:
    return 1.0 if any(rels[:k]) else 0.0


def mrr(rels: Sequence[int]) -> float:
    for i, r in enumerate(rels, 1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(rels: Sequence[int], k: int, n_relevant: Optional[int] = None) -> float:
    dcg = sum(r / math.log2(i + 1) for i, r in enumerate(rels[:k], 1))
    n_rel = n_relevant if n_relevant is not None else sum(rels)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(n_rel, k) + 1))
    return dcg / ideal if ideal else 0.0


def recall_at_k(covered_gold_sets: Sequence[set], n_gold: int, k: int) -> float:
    """covered_gold_sets[i] = set of gold item ids covered by the i-th retrieved item."""
    if n_gold == 0:
        return 0.0
    covered = set().union(*covered_gold_sets[:k]) if covered_gold_sets[:k] else set()
    return len(covered) / n_gold


def retrieval_scores(covered: Sequence[set], n_gold: int, ks: Iterable[int] = (1, 3, 5, 10)) -> dict:
    rels = [1 if c else 0 for c in covered]
    out = {"mrr": mrr(rels)}
    for k in ks:
        out[f"p@{k}"] = precision_at_k(rels, k)
        out[f"r@{k}"] = recall_at_k(covered, n_gold, k)
        out[f"hit@{k}"] = hit_at_k(rels, k)
        # several chunks can cover the same gold item, so the ideal ranking holds at least sum(rels) relevant items
        out[f"ndcg@{k}"] = ndcg_at_k(rels, k, n_relevant=max(n_gold, sum(rels), 1))
    return out


# ----------------------------------------------------------------------------- answers
def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def max_over_golds(fn, pred: str, golds: Sequence[str]) -> float:
    return max((fn(pred, g) for g in golds), default=0.0)


def to_float(x) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(",", "").replace("$", "").replace("₹", "")
    s = s.rstrip("%").strip()
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def numeric_match(pred, gold, rel_tol: float = 0.01, percent_aware: bool = True) -> bool:
    p, g = to_float(pred), to_float(gold)
    if p is None or g is None:
        return False
    if math.isclose(p, g, rel_tol=rel_tol, abs_tol=1e-6):
        return True
    if percent_aware and (math.isclose(p * 100, g, rel_tol=rel_tol) or math.isclose(p, g * 100, rel_tol=rel_tol)):
        return True
    return False


def relaxed_accuracy(pred: str, gold: str, tol: float = 0.05) -> float:
    p, g = to_float(pred), to_float(gold)
    if p is not None and g is not None:
        return float(abs(p - g) <= tol * abs(g) if g != 0 else p == g)
    return exact_match(pred, gold)


# ----------------------------------------------------------------------------- classification
def binary_report(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    tpr = rec
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1,
            "accuracy": (tp + tn) / max(len(y_true), 1), "balanced_accuracy": (tpr + tnr) / 2}


def roc_auc(scores_pos: Sequence[float], scores_neg: Sequence[float]) -> float:
    """Mann-Whitney U estimate of AUC (probability a positive outranks a negative)."""
    if not scores_pos or not scores_neg:
        return float("nan")
    wins = 0.0
    for p in scores_pos:
        for n in scores_neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(scores_pos) * len(scores_neg))
