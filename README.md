# Iris Classifier

[![CI](https://github.com/midnighttalehouse-star/Iris-Classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/midnighttalehouse-star/Iris-Classifier/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Code style: ruff](https://img.shields.io/badge/style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Coverage](https://img.shields.io/badge/coverage-98%25-brightgreen.svg)](#testing)

A small, reproducible machine-learning project that classifies Iris flowers into their
three species — *setosa*, *versicolor*, *virginica* — from four petal and sepal
measurements. It is deliberately built like a production project rather than a notebook
dump: a packaged library with a clean data → model → CLI layering, three swappable
estimators, cross-validated model selection, a full test suite, linting, and continuous
integration.

---

## Table of contents

- [Results at a glance](#results-at-a-glance)
- [The data](#the-data)
- [Method](#method)
- [Quickstart](#quickstart)
- [Command-line interface](#command-line-interface)
- [Project structure](#project-structure)
- [Testing & quality](#testing)
- [Reproducibility](#reproducibility)
- [License](#license)

---

## Results at a glance

All three estimators are compared with **5-fold stratified cross-validation** on the full
dataset (seeded, so the numbers below reproduce exactly):

| Model | CV accuracy (mean ± std) |
| --- | --- |
| K-nearest neighbours | **0.973 ± 0.025** |
| Random forest | 0.960 ± 0.039 |
| Support vector machine | 0.960 ± 0.039 |

<p align="center">
  <img src="assets/model_comparison.png" alt="Cross-validated accuracy per model" width="480">
</p>

On a held-out 20% test split, the default random forest misclassifies only a couple of
the *versicolor* / *virginica* boundary cases — the two species that genuinely overlap:

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion matrix on the held-out test set" width="420">
</p>

Petal length and width carry almost all of the signal; sepal width is nearly useless — a
result that matches the exploratory plots below.

<p align="center">
  <img src="assets/feature_importance.png" alt="Random forest feature importances" width="460">
</p>

## The data

The [Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset)
is 150 samples, 50 per species, with four numeric features. It ships with scikit-learn, so
there is nothing to download. The pair-plot below shows why it is a good teaching problem:
*setosa* is linearly separable from the rest, while *versicolor* and *virginica* overlap
slightly in petal space — exactly where the model's few errors land.

<p align="center">
  <img src="assets/pairplot.png" alt="Pairwise feature relationships colored by species" width="620">
</p>

## Method

- **Split** — a stratified 80/20 train/test split, seeded (`data.py`).
- **Pipeline** — every model is a scikit-learn `Pipeline` of `StandardScaler` → estimator,
  so scale-sensitive models (SVM, KNN) work without leaking test statistics into training.
- **Model selection** — accuracy is estimated with stratified k-fold cross-validation
  rather than a single split, so the reported numbers aren't a lucky fold.
- **Evaluation** — a classification report + confusion matrix on the held-out set, plus the
  figures above, all regenerated deterministically by `python -m iris_classifier.figures`.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate       # macOS / Linux

pip install -e ".[dev]"           # or: pip install -r requirements.txt
```

## Command-line interface

Installing the package exposes four console commands (equivalently
`python -m iris_classifier.<name>`):

```bash
# Train + evaluate; writes models/iris_model.joblib, a text report, and a PNG
iris-train                       # random_forest (default)
iris-train --model knn           # random_forest | svm | knn
iris-train --no-plot             # skip the confusion-matrix image

# Cross-validate every estimator (writes nothing to disk)
iris-compare

# Classify one flower: sepal_length sepal_width petal_length petal_width
iris-predict 5.1 3.5 1.4 0.2     # -> setosa

# Regenerate the figures embedded in this README
iris-figures
```

A `Makefile` wraps the common tasks — run `make help` to list them (`make train`,
`make test`, `make lint`, `make figures`, …).

## Project structure

```
iris_classifier/
  data.py        # dataset loading + reproducible stratified split
  model.py       # estimator registry + pipeline + joblib save/load
  evaluate.py    # cross-validation, shared by the CLI and figure generator
  plots.py       # headless (Agg) figure renderers
  train.py       # CLI: train, evaluate, persist
  predict.py     # CLI: classify one flower
  compare.py     # CLI: cross-validate every estimator
  figures.py     # CLI: regenerate README assets
tests/           # pipeline, evaluation, and end-to-end CLI tests
assets/          # committed figures rendered into this README
.github/workflows/ci.yml   # lint + format + tests on 3.11 and 3.12
```

The dependency direction is one-way: `data → model → {evaluate, plots} → CLIs`. The CLIs
own argument parsing and I/O only; they contain no modeling logic.

## Testing

```bash
pytest                              # whole suite
pytest --cov --cov-report=term-missing   # with coverage (~98%)
pytest tests/test_cli.py::test_predict_cli_after_train   # a single test
```

The suite covers the pipeline (split shapes, per-model accuracy ≥ 0.9, save/load
round-trip), the cross-validation helpers, and every CLI end-to-end in an isolated temp
directory. `ruff check` and `ruff format --check` gate style, and GitHub Actions runs all
of it on every push across Python 3.11 and 3.12.

## Reproducibility

A single `RANDOM_STATE = 42` in `data.py` seeds the split, the estimators, and the
cross-validation folds, so every number and figure in this README regenerates
byte-for-byte. Generated model/report artifacts are git-ignored; the `assets/` figures are
committed so the results render on GitHub without running anything.

## License

Released under the [MIT License](LICENSE).
