import numpy as np
import pandas as pd
import pytest

# ── helpers ──────────────────────────────────────────────────────────────────

def _make_cuad_df():
    """Minimal synthetic CUAD DataFrame for testing."""
    rows = []
    for contract_idx in range(10):
        title = f"Contract_{contract_idx}"
        for clause in ["Governing Law", "Non-Compete", "Rare Clause"]:
            has_answer = (clause != "Rare Clause") or (contract_idx == 0)
            rows.append({
                "contract_title": title,
                "clause_type": clause,
                "contract_text": f"text of {title}",
                "has_answer": has_answer,
                "answer_texts": ["span"] if has_answer else [],
                "answer_starts": [5] if has_answer else [],
                "answer_count": 1 if has_answer else 0,
            })
    return pd.DataFrame(rows)


def test_filter_clauses_drops_below_threshold():
    from preprocessing import filter_clauses
    df = _make_cuad_df()
    filtered, excluded = filter_clauses(df, min_positives=5)
    assert "Rare Clause" in excluded
    assert "Rare Clause" not in filtered["clause_type"].values


def test_filter_clauses_keeps_above_threshold():
    from preprocessing import filter_clauses
    df = _make_cuad_df()
    filtered, excluded = filter_clauses(df, min_positives=5)
    assert "Governing Law" in filtered["clause_type"].values
    assert "Non-Compete" in filtered["clause_type"].values


def test_filter_clauses_excluded_is_dict_with_counts():
    from preprocessing import filter_clauses
    df = _make_cuad_df()
    _, excluded = filter_clauses(df, min_positives=5)
    assert isinstance(excluded, dict)
    assert excluded["Rare Clause"] == 1
