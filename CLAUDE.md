# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A small scikit-learn project that classifies Iris flowers into three species from
four measurements. The code is organized as an installable package (`iris_classifier/`)
whose modules double as CLI entry points (console scripts and `python -m`).

## Commands

All commands assume the virtualenv is active (`.venv`). This is a Windows repo.

```bash
# One-time setup
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell
pip install -e ".[dev]"           # editable install with ruff + pytest-cov

# Train + evaluate; writes models/iris_model.joblib, a text report, and a PNG
python -m iris_classifier.train                 # random_forest (default)
python -m iris_classifier.train --model svm     # or: random_forest | svm | knn
python -m iris_classifier.train --no-plot       # skip the confusion-matrix PNG

python -m iris_classifier.compare               # cross-validate all estimators
python -m iris_classifier.predict 5.1 3.5 1.4 0.2   # classify one flower
python -m iris_classifier.figures               # regenerate assets/ README figures

# Quality gates (these are exactly what CI runs)
ruff check . && ruff format --check .
pytest --cov --cov-report=term-missing
pytest tests/test_cli.py::test_predict_cli_after_train   # a single test
```

Console scripts (`iris-train`, `iris-predict`, `iris-compare`, `iris-figures`) are
declared in `pyproject.toml` and available after the editable install. `make help` lists
convenience targets. Entry points run as modules, keeping the package-relative imports
(`from .data import ...`) working.

## Architecture

One-way dependency direction: `data → model → {evaluate, plots} → CLIs`. Keep it that way.

- **`data.py`** owns the dataset and the split. `load_dataset()` returns a `Dataset`
  dataclass bundling the split arrays with `feature_names`/`target_names`. Only module
  that touches `train_test_split`.
- **`model.py`** owns the estimators and persistence. `build_model(name)` returns a
  `Pipeline` (StandardScaler → chosen estimator). Estimators are registered in
  `_estimators()` and enumerated by `MODEL_NAMES` (`random_forest`, `svm`, `knn`); the
  shared StandardScaler lets the scale-sensitive ones (SVM, KNN) drop in unchanged. **To
  add a model, add one entry to `_estimators()`** — the CLIs, `--model` choices, the
  parametrized accuracy test, and the comparison figure all pick it up automatically.
- **`evaluate.py`** owns cross-validation (`cross_validate_all()` → `list[CVResult]`),
  shared by `compare.py` (text) and `figures.py` (chart) so the numbers can't drift apart.
- **`plots.py`** renders figures. It forces matplotlib's Agg backend at import so runs stay
  headless; callers import it lazily so `--no-plot` paths never pay the matplotlib cost.
- **`train.py` / `predict.py` / `compare.py` / `figures.py`** are thin CLIs — argument
  parsing and I/O only, no modeling logic.

`RANDOM_STATE = 42` lives in `data.py` and seeds the split, the estimators, and the CV
folds. It is the single source of reproducibility — change it in one place.

## Assets vs artifacts (important distinction)

- **`assets/`** is **committed**. These are the figures embedded in the README, regenerated
  deterministically by `python -m iris_classifier.figures`. If a change alters model
  behavior or plotting, regenerate them so the README stays truthful.
- **`models/` and `reports/`** are **gitignored** rebuildable output — never edit by hand.

## Conventions

- Reproducibility is a hard requirement: any new randomized step must thread
  `RANDOM_STATE` through rather than seeding independently.
- `test_model_trains_and_scores_well` is parametrized over every `MODEL_NAMES` entry and
  asserts accuracy ≥ 0.9. A drop below that is a real regression; an estimator that can't
  clear it doesn't belong in the registry.
- CI (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`, and `pytest`
  on Python 3.11 and 3.12. Run those three locally before pushing — keep the build green.
- Console output stays ASCII (e.g. `+/-`, not `±`) so it renders in the Windows console.
