"""Tests for the cross-validation helpers."""

from iris_classifier.evaluate import CVResult, cross_validate_all
from iris_classifier.model import MODEL_NAMES


def test_cross_validate_all_covers_every_model():
    results = cross_validate_all(folds=3)
    assert [r.name for r in results] == list(MODEL_NAMES)
    # Every registered estimator should comfortably clear chance on Iris.
    assert all(r.mean >= 0.9 for r in results)
    assert all(0.0 <= r.std <= 0.2 for r in results)


def test_cvresult_format_row_is_aligned():
    row = CVResult("knn", 0.973, 0.025).format_row()
    assert row.startswith("knn")
    assert "0.973" in row and "0.025" in row
