"""Predict the Iris species for a single flower measurement.

    python -m iris_classifier.predict 5.1 3.5 1.4 0.2

Arguments are, in order:
    sepal length (cm), sepal width (cm), petal length (cm), petal width (cm)
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.datasets import load_iris

from .model import load_model

FEATURE_ORDER = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def predict(measurements: list[float]) -> str:
    """Return the predicted species name for one set of measurements."""
    if len(measurements) != len(FEATURE_ORDER):
        raise ValueError(
            f"Expected {len(FEATURE_ORDER)} measurements "
            f"({', '.join(FEATURE_ORDER)}), got {len(measurements)}."
        )
    model = load_model()
    target_names = load_iris().target_names
    prediction = model.predict(np.array([measurements]))[0]
    return str(target_names[prediction])


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one Iris flower.")
    parser.add_argument("sepal_length", type=float)
    parser.add_argument("sepal_width", type=float)
    parser.add_argument("petal_length", type=float)
    parser.add_argument("petal_width", type=float)
    args = parser.parse_args()

    species = predict(
        [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width]
    )
    print(species)


if __name__ == "__main__":
    main()
