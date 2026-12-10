import numpy as np
import pandas as pd
import pytest

from ds507.evaluate import aligned_prediction, match_bootstrap, summarize


def test_metrics_distinguish_explicit_and_implicit():
    test = pd.DataFrame({"label": [1, 1, 0, 0], "intent": ["E", "I", "A", "O"]})
    metrics = summarize(test, np.array([1, 0, 1, 0]))
    assert metrics["confusion"] == [[1, 1], [1, 1]]
    assert metrics["toxic_f1"] == 0.5
    assert metrics["intent"]["E"]["positive_rate"] == 1
    assert metrics["intent"]["I"]["positive_rate"] == 0


def test_alignment_preserves_id_identity_and_rejects_partial_predictions(tmp_path):
    path = tmp_path / "pred.csv"
    test = pd.DataFrame({"row_id": [10, 20]})
    data = pd.DataFrame({"row_id": [20, 10], "predicted": [0, 1], "score": [-0.7, 1]})
    data.to_csv(path, index=False)
    assert aligned_prediction(path, test).tolist() == [1, 0]
    data.iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="one prediction per test ID"):
        aligned_prediction(path, test)


def test_paired_bootstrap_uses_same_resamples_for_identical_models():
    test = pd.DataFrame(
        {
            "match_id": [1, 1, 2, 2],
            "label": [1, 0, 1, 0],
            "intent": ["E", "A", "I", "O"],
        }
    )
    same = np.array([1, 0, 1, 0])
    report = match_bootstrap(test, {"svm": same, "qwen_adapted": same}, draws=20)
    assert report["groups"] == 2
    assert report["pairs"]["qwen_adapted_minus_svm"]["toxic_f1_delta_ci95"] == [0, 0]
