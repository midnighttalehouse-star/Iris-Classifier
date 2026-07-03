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

Train the model (writes `models/iris_model.joblib`, a text report, and a
`reports/confusion_matrix.png` — pass `--no-plot` to skip the image):

```bash
python -m iris_classifier.train                # random_forest (default)
python -m iris_classifier.train --model knn    # random_forest | svm | knn
```

Compare all estimators with cross-validation (nothing written to disk):

```bash
python -m iris_classifier.compare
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
| `iris_classifier/compare.py` | CLI entry point: cross-validate all estimators |
| `tests/` | Pipeline sanity and round-trip tests |

## License

Released under the [MIT License](LICENSE).
