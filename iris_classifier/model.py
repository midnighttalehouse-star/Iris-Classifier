"""Model definition and persistence."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import RANDOM_STATE

# Default location for the serialized pipeline.
DEFAULT_MODEL_PATH = Path("models/iris_model.joblib")


def build_model() -> Pipeline:
    """Build the classification pipeline (scaler + random forest).

    The scaler is not needed by the random forest itself, but keeping it in
    the pipeline means swapping in a scale-sensitive estimator (SVM, KNN)
    requires no changes to callers.
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                ),
            ),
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
