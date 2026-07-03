"""Model definition and persistence."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import RANDOM_STATE

# Default location for the serialized pipeline.
DEFAULT_MODEL_PATH = Path("models/iris_model.joblib")

# The default estimator when none is named.
DEFAULT_MODEL = "random_forest"


def _estimators() -> dict[str, ClassifierMixin]:
    """Return a fresh (unfitted) estimator for each supported model name.

    Built lazily so every call yields independent instances — reusing an
    estimator across pipelines would share fitted state between them.
    """
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "svm": SVC(kernel="rbf", random_state=RANDOM_STATE),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }


# Names accepted by build_model()/the CLIs. Public so callers can enumerate.
MODEL_NAMES = tuple(_estimators().keys())


def build_model(name: str = DEFAULT_MODEL) -> Pipeline:
    """Build a classification pipeline (scaler + chosen estimator).

    The scaler is not needed by the random forest, but keeping it in the
    pipeline means the scale-sensitive estimators (SVM, KNN) work unchanged
    and callers never have to know which estimator is inside.
    """
    estimators = _estimators()
    if name not in estimators:
        raise ValueError(
            f"Unknown model {name!r}. Choose one of: {', '.join(MODEL_NAMES)}."
        )
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", estimators[name]),
        ]
    )


def save_model(model: Pipeline, path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Persist a fitted pipeline to disk, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a fitted pipeline from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"No model found at {path}. Run `python -m iris_classifier.train` first."
        )
    return joblib.load(path)
