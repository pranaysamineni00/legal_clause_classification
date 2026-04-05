import pytest
import pandas as pd

from preprocessing import filter_clauses, build_chunk_examples, build_contract_records, split_contract_records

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
    df = _make_cuad_df()
    filtered, excluded = filter_clauses(df, min_positives=5)
    assert "Rare Clause" in excluded
    assert "Rare Clause" not in filtered["clause_type"].values


def test_filter_clauses_keeps_above_threshold():
    df = _make_cuad_df()
    filtered, excluded = filter_clauses(df, min_positives=5)
    assert "Governing Law" in filtered["clause_type"].values
    assert "Non-Compete" in filtered["clause_type"].values


def test_filter_clauses_excluded_is_dict_with_counts():
    df = _make_cuad_df()
    _, excluded = filter_clauses(df, min_positives=5)
    assert isinstance(excluded, dict)
    assert excluded["Rare Clause"] == 1


def test_build_chunk_examples_labels_positive_chunk():
    """A chunk overlapping a known answer span must have that clause labelled 1."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=True)
    clause_to_id = {"Governing Law": 0, "Non-Compete": 1}

    records = [
        {
            "contract_title": "C1",
            "contract_text": "This agreement is governed by the laws of New York.",
            "clause_spans": {"Governing Law": [(18, 46)]},
        }
    ]
    examples = build_chunk_examples(records, clause_to_id, tokenizer, max_length=64, stride=16)
    assert len(examples) >= 1
    # At least one chunk should have Governing Law = 1
    governing_law_hits = [e for e in examples if e["labels"][0] == 1.0]
    assert len(governing_law_hits) >= 1
    # Non-Compete should be 0 everywhere
    assert all(e["labels"][1] == 0.0 for e in examples)


def test_split_contract_records_80_10_10():
    rows = []
    for i in range(100):
        rows.append({
            "contract_title": f"C{i}", "clause_type": "Governing Law",
            "contract_text": "text", "has_answer": True,
            "answer_texts": ["t"], "answer_starts": [0], "answer_count": 1,
        })
    df = pd.DataFrame(rows)
    records = build_contract_records(df)
    train, val, test = split_contract_records(records, seed=42)
    assert len(train) == 80
    assert len(val) == 10
    assert len(test) == 10


def test_split_contract_records_raises_on_bad_sizes():
    from preprocessing import split_contract_records
    with pytest.raises(ValueError):
        split_contract_records([], train_size=0.8, val_size=0.1, test_size=0.5)
