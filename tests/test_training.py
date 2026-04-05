import pandas as pd
import pytest


def test_model_artifacts_dataclass_fields():
    from training import ModelArtifacts
    import numpy as np
    ma = ModelArtifacts(
        model_name="Test",
        model=None,
        tokenizer=None,
        best_threshold=0.5,
        val_metrics={"micro_f1": 0.7},
        history=pd.DataFrame(),
        id_to_clause={0: "A"},
        val_logits=np.zeros((5, 1)),
        val_labels=np.zeros((5, 1)),
    )
    assert ma.model_name == "Test"
    assert ma.best_threshold == pytest.approx(0.5)


def test_train_tfidf_lr_smoke():
    from training import train_tfidf_lr, ModelArtifacts
    import pandas as pd
    import numpy as np

    rows = []
    for i in range(60):
        rows.append({
            "contract_title": f"C{i}", "clause_type": "Governing Law",
            "contract_text": f"agreement governed by law number {i}",
            "has_answer": i % 3 != 0,
            "answer_texts": ["governed"] if i % 3 != 0 else [],
            "answer_starts": [10] if i % 3 != 0 else [],
            "answer_count": 1 if i % 3 != 0 else 0,
        })
    for i in range(60):
        rows.append({
            "contract_title": f"C{i}", "clause_type": "Non-Compete",
            "contract_text": f"agreement governed by law number {i}",
            "has_answer": i % 2 == 0,
            "answer_texts": ["compete"] if i % 2 == 0 else [],
            "answer_starts": [5] if i % 2 == 0 else [],
            "answer_count": 1 if i % 2 == 0 else 0,
        })
    df = pd.DataFrame(rows)

    from preprocessing import build_clause_mappings, build_contract_records, split_contract_records
    clause_to_id, id_to_clause = build_clause_mappings(df)
    records = build_contract_records(df)
    train_r, val_r, _ = split_contract_records(records, seed=42)

    train_titles = {r["contract_title"] for r in train_r}
    val_titles   = {r["contract_title"] for r in val_r}
    train_df = df[df["contract_title"].isin(train_titles)]
    val_df   = df[df["contract_title"].isin(val_titles)]

    artifacts = train_tfidf_lr(train_df, val_df, id_to_clause)
    assert isinstance(artifacts, ModelArtifacts)
    assert artifacts.model_name == "TF-IDF + LR"
    assert artifacts.val_logits.shape[1] == 2


def test_train_bert_cuad_smoke():
    """Smoke test: 1 epoch, 2 batches — verifies output shape and types."""
    from training import train_bert_cuad, ModelArtifacts
    from preprocessing import prepare_chunked_splits
    import pandas as pd
    import numpy as np

    rows = []
    for i in range(30):
        for clause in ["Governing Law", "Non-Compete"]:
            rows.append({
                "contract_title": f"C{i}", "clause_type": clause,
                "contract_text": f"This agreement number {i} is governed by the laws of jurisdiction {i % 5}.",
                "has_answer": i % 2 == 0,
                "answer_texts": ["governed"] if i % 2 == 0 else [],
                "answer_starts": [14] if i % 2 == 0 else [],
                "answer_count": 1 if i % 2 == 0 else 0,
            })
    df = pd.DataFrame(rows)
    splits = prepare_chunked_splits(df, model_name="distilbert-base-uncased",
                                    max_length=64, stride=16, seed=42)

    artifacts = train_bert_cuad(
        train_dataset=splits["train_dataset"],
        val_dataset=splits["val_dataset"],
        train_examples=splits["train_examples"],
        model_name="distilbert-base-uncased",
        tokenizer=splits["tokenizer"],
        id_to_clause=splits["id_to_clause"],
        epochs=1,
        batch_size=4,
        max_train_batches=2,
        max_val_batches=2,
    )
    assert isinstance(artifacts, ModelArtifacts)
    assert artifacts.model_name == "BERT (CUAD)"
    assert artifacts.val_logits.shape[1] == 2
    assert artifacts.val_labels.shape[1] == 2
