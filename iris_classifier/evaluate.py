"""Reusable evaluation logic shared by the CLI and the figure generator."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .data import RANDOM_STATE
from .model import MODEL_NAMES, build_model


@dataclass(frozen=True)
class CVResult:
    """Cross-validated accuracy for one estimator."""

    name: str
    mean: float
    std: float

    def format_row(self, width: int = 16) -> str:
        return f"{self.name:<{width}}{self.mean:.3f} +/- {self.std:.3f}"


def cross_validate_all(folds: int = 5) -> list[CVResult]:
    """Cross-validate every registered estimator on the full dataset.

    Uses stratified folds so class balance is preserved, and a fixed seed so
    the numbers are identical run to run — reviewers can reproduce them exactly.
    """
    bunch = load_iris()
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)

    results: list[CVResult] = []
    for name in MODEL_NAMES:
        scores = cross_val_score(
            build_model(name), bunch.data, bunch.target, cv=cv, scoring="accuracy"
        )
        results.append(
            CVResult(name=name, mean=float(scores.mean()), std=float(scores.std()))
        )
    return results
