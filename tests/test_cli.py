"""End-to-end tests driving the command-line entry points.

Each test runs in a fresh temp working directory (the CLIs write relative paths
like ``models/`` and ``reports/``), so nothing leaks into the real tree.
"""

import sys

import pytest

from iris_classifier import compare, figures, predict, train
from iris_classifier.predict import predict as predict_one


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", list(argv))


def test_train_writes_all_artifacts(in_tmp, monkeypatch):
    _run(monkeypatch, "iris-train", "--model", "knn")
    train.main()
    assert (in_tmp / "models" / "iris_model.joblib").exists()
    assert (in_tmp / "reports" / "classification_report.txt").exists()
    assert (in_tmp / "reports" / "confusion_matrix.png").exists()


def test_train_no_plot_skips_image(in_tmp, monkeypatch):
    _run(monkeypatch, "iris-train", "--no-plot")
    train.main()
    assert not (in_tmp / "reports" / "confusion_matrix.png").exists()


def test_predict_cli_after_train(in_tmp, monkeypatch, capsys):
    _run(monkeypatch, "iris-train")
    train.main()
    _run(monkeypatch, "iris-predict", "5.1", "3.5", "1.4", "0.2")
    predict.main()
    assert capsys.readouterr().out.strip().splitlines()[-1] == "setosa"


def test_predict_rejects_wrong_arity():
    with pytest.raises(ValueError):
        predict_one([1.0, 2.0])


def test_compare_cli_lists_every_model(in_tmp, monkeypatch, capsys):
    _run(monkeypatch, "iris-compare", "--folds", "3")
    compare.main()
    out = capsys.readouterr().out
    assert "random_forest" in out and "svm" in out and "knn" in out


def test_figures_cli_writes_assets(in_tmp, monkeypatch):
    _run(monkeypatch, "iris-figures")
    figures.main()
    for name in (
        "pairplot",
        "confusion_matrix",
        "feature_importance",
        "model_comparison",
    ):
        assert (in_tmp / "assets" / f"{name}.png").exists()
