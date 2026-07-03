# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A small scikit-learn project that classifies Iris flowers into three species from
four measurements. The code is organized as an importable package (`iris_classifier/`)
whose modules double as CLI entry points invoked with `python -m`.

## Commands

All commands assume the virtualenv is active (`.venv`). Dependencies live in `requirements.txt`.

```bash
# One-time setup
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell (this is a Windows repo)
pip install -r requirements.txt

# Train + evaluate; writes models/iris_model.joblib and reports/classification_report.txt
python -m iris_classifier.train                 # random_forest (default)
python -m iris_classifier.train --model svm     # or: random_forest | svm | knn
python -m iris_classifier.train --no-plot       # skip the confusion-matrix PNG

# Cross-validate every estimator side by side (writes nothing to disk)
python -m iris_classifier.compare

# Classify one flower: sepal_length sepal_width petal_length petal_width
python -m iris_classifier.predict 5.1 3.5 1.4 0.2

# Tests
pytest                                  # whole suite
pytest tests/test_pipeline.py::test_model_roundtrip   # single test
```

Entry points are run as modules (`python -m iris_classifier.train`), not as files —
this keeps the package-relative imports (`from .data import ...`) working.

## Architecture

The data → model → CLI layering is deliberate; keep the dependency direction one-way:

- **`data.py`** owns the dataset and the train/test split. `load_dataset()` returns a
  `Dataset` dataclass bundling the split arrays with `feature_names`/`target_names`.
  It is the only module that touches `train_test_split`.
- **`model.py`** owns the estimators and persistence. `build_model(name)` returns a
  `Pipeline` (StandardScaler → chosen estimator); `save_model`/`load_model` handle the
  joblib round-trip. Estimators are registered in `_estimators()` and enumerated by
  `MODEL_NAMES` (`random_forest`, `svm`, `knn`); the shared StandardScaler is what lets
  the scale-sensitive ones (SVM, KNN) drop in unchanged. To add a model, add one entry
  to `_estimators()` — the CLIs, choices, and parametrized tests pick it up automatically.
- **`train.py`** / **`predict.py`** / **`compare.py`** are thin CLIs over the two modules
  above. They own argument parsing and I/O (printing, writing reports), not modeling
  logic. `compare.py` cross-validates all `MODEL_NAMES` and writes nothing to disk.
- **`plots.py`** renders evaluation figures. It forces matplotlib's Agg backend at
  import so training stays headless; `train.py` imports it lazily so `--no-plot` runs
  never pay the matplotlib import cost.

`RANDOM_STATE = 42` lives in `data.py` and is imported by `model.py` — it is the single
source of reproducibility for both the split and the estimator. Change it in one place.

## Conventions

- Reproducibility is a hard requirement: any new randomized step must thread
  `RANDOM_STATE` through rather than seeding independently.
- Generated artifacts (`models/`, `reports/`) are gitignored — treat them as
  rebuildable output, never edit by hand.
- `test_model_trains_and_scores_well` is parametrized over every `MODEL_NAMES` entry and
  asserts accuracy ≥ 0.9. A drop below that is a real regression, not a threshold to relax;
  a newly added estimator that can't clear it doesn't belong in the registry.
