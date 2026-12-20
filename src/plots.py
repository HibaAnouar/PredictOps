"""Matplotlib figures written to reports/figures."""

import matplotlib

matplotlib.use("Agg")  # write figures to files; no window needed

import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import FIGURES_DIR

# A colour-blind-checked order.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "figure.dpi": 120,
    }
)


def save_figure(fig, name):
    """Save and close a figure, and return its path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_pr_and_roc(y_true, scores_by_model, name, title):
    """Precision-recall and ROC curves side by side, one line per model."""
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.5))
    for color, (label, scores) in zip(COLORS, scores_by_model.items()):
        precision, recall, _ = precision_recall_curve(y_true, scores)
        # "steps-post" matches how Average Precision sums the curve (no interpolation).
        ax_pr.plot(recall, precision, color=color, label=label, drawstyle="steps-post")
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax_roc.plot(fpr, tpr, color=color, label=label)
    ax_pr.axhline(y_true.mean(), color=MUTED, linestyle=":", linewidth=1.5)
    ax_pr.text(0.0, y_true.mean() + 0.02, f"failure rate {y_true.mean():.1%}", color=MUTED)
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall", ylim=(0, 1.03))
    ax_roc.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1.5)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax_roc.legend(loc="lower right")
    fig.suptitle(title)
    return save_figure(fig, name)


def plot_cost_curve(table, selected, name="cost_vs_threshold"):
    """Total validation cost for each threshold, marking the selected one and 0.5."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(table["threshold"], table["cost"], color=COLORS[0])
    for threshold, color, label in [(selected, COLORS[1], "selected"), (0.5, MUTED, "default")]:
        row = table.loc[(table["threshold"] - threshold).abs().idxmin()]
        ax.plot(
            threshold,
            row["cost"],
            "o",
            markersize=9,
            color=color,
            label=f"{label}: t = {threshold:g}, EUR {row['cost']:,.0f}",
        )
    ax.set(
        xlabel="Decision threshold",
        ylabel="Total error cost (EUR)",
        title="Validation cost vs threshold (illustrative costs)",
        ylim=(0, None),
    )
    ax.legend(loc="upper left")
    return save_figure(fig, name)


def plot_calibration(y_true, scores_by_label, name="calibration_validation"):
    """Reliability plot: mean score in each bin vs the observed failure rate."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle=":", label="perfect calibration")
    for color, (label, scores) in zip(COLORS, scores_by_label.items()):
        observed, predicted = calibration_curve(y_true, scores, n_bins=5, strategy="uniform")
        ax.plot(predicted, observed, "o-", color=color, label=label)
    ax.set(
        xlabel="Mean predicted score",
        ylabel="Observed failure rate",
        title="Reliability plot (validation)",
    )
    ax.legend(loc="upper left")
    return save_figure(fig, name)


def plot_confusion_matrices(matrices, name, title):
    """One confusion matrix per entry of {subtitle: 2x2 array}."""
    fig, axes = plt.subplots(1, len(matrices), figsize=(4 * len(matrices), 3.8), squeeze=False)
    cells = [["TN", "FP"], ["FN", "TP"]]
    for ax, (subtitle, matrix) in zip(axes[0], matrices.items()):
        share = matrix / matrix.sum(axis=1, keepdims=True)  # colour = share of the actual class
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                color = "white" if share[i, j] > 0.5 else INK
                text = f"{cells[i][j]}\n{matrix[i, j]:,}"
                ax.text(j, i, text, ha="center", va="center", color=color)
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual", title=subtitle)
        ax.set_xticklabels(["normal", "failure"])
        ax.set_yticklabels(["normal", "failure"])
        ax.grid(False)
    fig.suptitle(title)
    fig.tight_layout()
    return save_figure(fig, name)
