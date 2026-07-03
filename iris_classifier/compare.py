"""Compare the available estimators with cross-validation.

    python -m iris_classifier.compare

Reports mean/std accuracy across stratified folds so the numbers don't hinge
on a single train/test split. Trains nothing to disk — use `train` for that.
"""

from __future__ import annotations

import argparse

from .evaluate import cross_validate_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validate every estimator.")
    parser.add_argument(
        "--folds", type=int, default=5, help="Number of cross-validation folds."
    )
    args = parser.parse_args()

    print(f"{'model':<16}{'accuracy (mean +/- std)'}")
    print("-" * 44)
    for result in cross_validate_all(folds=args.folds):
        print(result.format_row())


if __name__ == "__main__":
    main()
