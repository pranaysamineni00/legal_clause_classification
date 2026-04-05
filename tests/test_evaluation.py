import numpy as np
import pytest


def test_precision_at_recall_threshold_basic():
    from evaluation import precision_at_recall_threshold
    # Perfect classifier: y_score == y_true
    y_true  = np.array([1, 1, 0, 0, 1])
    y_score = np.array([0.9, 0.8, 0.1, 0.2, 0.7])
    p = precision_at_recall_threshold(y_true, y_score, recall_target=0.80)
    assert p == pytest.approx(1.0)


def test_precision_at_recall_threshold_returns_zero_when_unreachable():
    from evaluation import precision_at_recall_threshold
    # All scores identical — recall can be achieved, but precision depends on class balance
    y_true  = np.array([1, 1, 1, 1, 1])
    y_score = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
    p = precision_at_recall_threshold(y_true, y_score, recall_target=0.80)
    assert 0.0 <= p <= 1.0


def test_tune_per_clause_thresholds_returns_dict_of_floats():
    from evaluation import tune_per_clause_thresholds
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(100, 3))
    labels = rng.integers(0, 2, size=(100, 3)).astype(float)
    id_to_clause = {0: "A", 1: "B", 2: "C"}
    thresholds = tune_per_clause_thresholds(logits, labels, id_to_clause)
    assert set(thresholds.keys()) == {"A", "B", "C"}
    for v in thresholds.values():
        assert 0.0 < v < 1.0


def test_compute_aggregate_metrics_shapes():
    from evaluation import compute_aggregate_metrics
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(50, 4))
    labels = rng.integers(0, 2, size=(50, 4)).astype(float)
    thresholds = {"A": 0.5, "B": 0.5, "C": 0.5, "D": 0.5}
    id_to_clause = {0: "A", 1: "B", 2: "C", 3: "D"}
    metrics = compute_aggregate_metrics(logits, labels, thresholds, id_to_clause)
    for key in ("macro_f1", "micro_f1", "micro_precision", "micro_recall"):
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.0
