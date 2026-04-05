from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))


def precision_at_recall_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    recall_target: float = 0.80,
) -> float:
    """Precision at the highest threshold that achieves recall >= recall_target.

    Returns 0.0 if the class has no positives or recall_target is unreachable.
    """
    if y_true.sum() == 0:
        return 0.0
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    mask = recall >= recall_target
    if not mask.any():
        return 0.0
    return float(precision[mask].max())


def tune_per_clause_thresholds(
    logits: np.ndarray,
    labels: np.ndarray,
    id_to_clause: dict[int, str],
    thresholds: np.ndarray | None = None,
) -> dict[str, float]:
    """Find the threshold per clause that maximises per-clause F1 on the given logits.

    Returns dict mapping clause_name -> best_threshold (between 0 and 1).
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)
    probs = _sigmoid(logits)
    best: dict[str, float] = {}

    for clause_id, clause_name in id_to_clause.items():
        y_true = labels[:, clause_id].astype(int)
        y_score = probs[:, clause_id]
        best_f1 = -1.0
        best_t = 0.5
        for t in thresholds:
            preds = (y_score >= t).astype(int)
            f1 = f1_score(y_true, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        best[clause_name] = best_t
    return best


def compute_aggregate_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    thresholds: dict[int | str, float],
    id_to_clause: dict[int, str] | None = None,
) -> dict[str, float]:
    """Macro/micro F1, precision, recall using per-clause thresholds.

    thresholds keys may be clause_name (str) or clause_id (int).
    """
    probs = _sigmoid(logits)
    num_labels = logits.shape[1]
    preds = np.zeros_like(probs, dtype=int)

    for i in range(num_labels):
        key = id_to_clause[i] if (id_to_clause and i in id_to_clause) else i
        t = thresholds.get(key, 0.5)
        preds[:, i] = (probs[:, i] >= t).astype(int)

    int_labels = labels.astype(int)
    return {
        "macro_f1":        float(f1_score(int_labels, preds, average="macro",  zero_division=0)),
        "micro_f1":        float(f1_score(int_labels, preds, average="micro",  zero_division=0)),
        "micro_precision": float(precision_score(int_labels, preds, average="micro", zero_division=0)),
        "micro_recall":    float(recall_score(int_labels, preds, average="micro",    zero_division=0)),
    }
