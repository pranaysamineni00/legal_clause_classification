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
