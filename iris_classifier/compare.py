"""Compare the available estimators with cross-validation.

    python -m iris_classifier.compare

Reports mean/std accuracy across stratified folds so the numbers don't hinge
on a single train/test split. Trains nothing to disk — use `train` for that.
"""

from __future__ import annotations

import argparse

from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .data import RANDOM_STATE
from .model import MODEL_NAMES, build_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validate every estimator.")
    parser.add_argument(
        "--folds", type=int, default=5, help="Number of cross-validation folds."
    )
    args = parser.parse_args()

    bunch = load_iris()
    cv = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=RANDOM_STATE
    )

    print(f"{'model':<16}{'accuracy (mean +/- std)'}")
    print("-" * 44)
    for name in MODEL_NAMES:
        scores = cross_val_score(
            build_model(name), bunch.data, bunch.target, cv=cv, scoring="accuracy"
        )
        print(f"{name:<16}{scores.mean():.3f} +/- {scores.std():.3f}")


if __name__ == "__main__":
    main()
