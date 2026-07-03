"""Regenerate the figures embedded in the README.

    python -m iris_classifier.figures

Writes deterministic PNGs into ``assets/`` (which, unlike ``reports/``, is
tracked in git so the images render on GitHub without anyone running the code).
Everything here is seeded, so re-running reproduces byte-comparable results.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix

from .data import load_dataset
from .evaluate import cross_validate_all
from .model import build_model
from .plots import (
    save_confusion_matrix,
    save_feature_importance,
    save_model_comparison,
    save_pairplot,
)

ASSETS_DIR = Path("assets")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    bunch = load_iris()

    # 1. EDA: how separable are the classes in feature space?
    save_pairplot(
        bunch.data,
        bunch.target,
        list(bunch.feature_names),
        list(bunch.target_names),
        ASSETS_DIR / "pairplot.png",
    )

    # 2. Held-out confusion matrix + feature importance for the default model.
    data = load_dataset()
    model = build_model().fit(data.X_train, data.y_train)
    y_pred = model.predict(data.X_test)
    save_confusion_matrix(
        confusion_matrix(data.y_test, y_pred),
        data.target_names,
        ASSETS_DIR / "confusion_matrix.png",
    )
    save_feature_importance(
        model.named_steps["clf"].feature_importances_,
        data.feature_names,
        ASSETS_DIR / "feature_importance.png",
    )

    # 3. Cross-validated comparison across all estimators.
    results = cross_validate_all()
    save_model_comparison(
        [r.name for r in results],
        [r.mean for r in results],
        [r.std for r in results],
        ASSETS_DIR / "model_comparison.png",
    )

    print(f"Wrote figures to {ASSETS_DIR}/")


if __name__ == "__main__":
    main()
