"""Train the Iris classifier and write evaluation reports.

Run as a module so package-relative imports resolve:

    python -m iris_classifier.train
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from .data import load_dataset
from .model import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_PATH,
    MODEL_NAMES,
    build_model,
    save_model,
)

REPORTS_DIR = Path("reports")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Iris classifier.")
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=DEFAULT_MODEL,
        help="Which estimator to train.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to write the fitted model.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for evaluation.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip writing the confusion-matrix image.",
    )
    args = parser.parse_args()

    data = load_dataset(test_size=args.test_size)

    model = build_model(args.model)
    model.fit(data.X_train, data.y_train)

    y_pred = model.predict(data.X_test)
    report = classification_report(
        data.y_test, y_pred, target_names=data.target_names
    )
    matrix = confusion_matrix(data.y_test, y_pred)

    print(report)
    print("Confusion matrix:")
    print(matrix)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    if not args.no_plot:
        # Imported lazily so `--no-plot` runs never pay matplotlib's import cost.
        from .plots import save_confusion_matrix

        plot_path = save_confusion_matrix(
            matrix, data.target_names, REPORTS_DIR / "confusion_matrix.png"
        )
        print(f"Saved confusion-matrix plot to {plot_path}")

    saved_to = save_model(model, args.model_path)
    print(f"Saved model to {saved_to}")


if __name__ == "__main__":
    main()
