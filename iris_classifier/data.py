"""Dataset loading and train/test splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Fixed seed so splits and results are reproducible across runs.
RANDOM_STATE = 42


@dataclass
class Dataset:
    """A train/test split plus label metadata."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    target_names: list[str]


def load_dataset(test_size: float = 0.2) -> Dataset:
    """Load the Iris dataset and return a stratified train/test split."""
    bunch = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        bunch.data,
        bunch.target,
        test_size=test_size,
        stratify=bunch.target,
        random_state=RANDOM_STATE,
    )
    return Dataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(bunch.feature_names),
        target_names=list(bunch.target_names),
    )
