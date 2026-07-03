# Iris Classifier

A small, reproducible machine-learning project that classifies Iris flowers into
their three species (*setosa*, *versicolor*, *virginica*) from four petal/sepal
measurements, using scikit-learn.

## Setup

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Train the model (writes `models/iris_model.joblib` and a report under `reports/`):

```bash
python -m iris_classifier.train
```

Classify a single flower — `sepal_length sepal_width petal_length petal_width`:

```bash
python -m iris_classifier.predict 5.1 3.5 1.4 0.2
# -> setosa
```

## Tests

```bash
pytest
```

## Layout

| Path | Purpose |
| --- | --- |
| `iris_classifier/data.py` | Load the dataset, produce a reproducible train/test split |
| `iris_classifier/model.py` | Build the pipeline, save/load the fitted model |
| `iris_classifier/train.py` | CLI entry point: train, evaluate, persist |
| `iris_classifier/predict.py` | CLI entry point: classify one flower |
| `tests/` | Pipeline sanity and round-trip tests |
