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
import pandas as pd  # noqa: E402
from pandas.plotting import scatter_matrix  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

# Consistent per-class colors across every figure.
CLASS_COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def _finish(fig, path: Path, *, dpi: int = 120) -> Path:
    """Tighten layout, ensure the parent dir exists, save, and close."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)  # release the figure so repeated runs don't leak memory
    return path


def save_confusion_matrix(
    matrix: np.ndarray, target_names: list[str], path: Path
) -> Path:
    """Render a confusion matrix to an image file, creating parent dirs."""
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix, display_labels=target_names
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix")
    return _finish(fig, path)


def save_feature_importance(
    importances: np.ndarray, feature_names: list[str], path: Path
) -> Path:
    """Horizontal bar chart of feature importances, largest at the top."""
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(
        [feature_names[i] for i in order],
        importances[order],
        color="#4C72B0",
    )
    ax.set_xlabel("Importance (Gini)")
    ax.set_title("Random forest feature importance")
    return _finish(fig, path)


def save_model_comparison(
    names: list[str], means: list[float], stds: list[float], path: Path
) -> Path:
    """Bar chart of cross-validated accuracy per model, with std error bars."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, means, yerr=stds, capsize=6, color="#55A868")
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("CV accuracy")
    ax.set_title("Model comparison (5-fold stratified CV)")
    for x, mean in enumerate(means):
        ax.text(x, mean + 0.005, f"{mean:.3f}", ha="center", va="bottom")
    return _finish(fig, path)


def save_pairplot(
    data: np.ndarray,
    target: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
    path: Path,
) -> Path:
    """Scatter-matrix of the four features, points colored by species."""
    frame = pd.DataFrame(data, columns=[n.replace(" (cm)", "") for n in feature_names])
    colors = np.array(CLASS_COLORS)[target]
    axes = scatter_matrix(
        frame, figsize=(7, 7), diagonal="hist", color=colors, hist_kwds={"bins": 20}
    )
    fig = axes[0, 0].figure
    fig.suptitle("Iris feature relationships by species", y=1.02)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=CLASS_COLORS[i], label=name)
        for i, name in enumerate(target_names)
    ]
    fig.legend(handles=handles, loc="upper right")
    return _finish(fig, path)
