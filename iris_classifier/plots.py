"""Rendering of evaluation figures.

Matplotlib's non-interactive Agg backend is selected at import so training runs
headless (CI, no display) without popping a window or needing a GUI backend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (must follow use("Agg"))
import numpy as np  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402


def save_confusion_matrix(
    matrix: np.ndarray, target_names: list[str], path: Path
) -> Path:
    """Render a confusion matrix to an image file, creating parent dirs."""
    path.parent.mkdir(parents=True, exist_ok=True)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=target_names
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)  # release the figure so repeated runs don't leak memory
    return path
