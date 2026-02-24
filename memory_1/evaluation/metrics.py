"""Metrics for QA predictions: Accuracy, Exact Match, Token F1."""

import re
from typing import Any


def _normalize(s: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    if not isinstance(s, str):
        s = str(s).strip()
    return re.sub(r"\s+", " ", s.lower().strip())


def _tokenize(s: str) -> list[str]:
    """Simple whitespace tokenization; normalize tokens."""
    return _normalize(s).split()


def _token_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    """Token-level F1: overlap / pred_len (precision), overlap / ref_len (recall)."""
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum(1 for t in pred_tokens if t in ref_tokens)
    precision = common / len(pred_tokens) if pred_tokens else 0.0
    recall = common / len(ref_tokens) if ref_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(predicted: str, ground_truths: list[str]) -> bool:
    """True if normalized predicted equals any normalized ground truth."""
    p = _normalize(predicted)
    for g in ground_truths:
        if _normalize(g) == p:
            return True
    return False


def token_f1(predicted: str, ground_truths: list[str]) -> float:
    """Max token F1 between predicted and any ground truth."""
    if not ground_truths:
        return 0.0
    pt = _tokenize(predicted)
    best = 0.0
    for g in ground_truths:
        f = _token_f1(pt, _tokenize(g))
        if f > best:
            best = f
    return best


def compute_metrics(predictions: list[dict]) -> dict[str, float]:
    """Compute Accuracy (EM), Exact Match, and mean Token F1 over predictions.

    Each prediction: {question, ground_truths: list[str], predicted_answer: str}.
    """
    if not predictions:
        return {"accuracy": 0.0, "exact_match": 0.0, "token_f1": 0.0}
    em_count = 0
    f1_sum = 0.0
    for p in predictions:
        pred = p.get("predicted_answer") or ""
        refs = p.get("ground_truths") or []
        if exact_match(pred, refs):
            em_count += 1
        f1_sum += token_f1(pred, refs)
    n = len(predictions)
    return {
        "accuracy": em_count / n,
        "exact_match": em_count / n,
        "token_f1": f1_sum / n,
    }
