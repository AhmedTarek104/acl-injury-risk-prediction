"""
Shared evaluation utilities used across all three models.

Provides ROC/PR curve plots, confusion matrix, bootstrap AUC significance test,
classification report printer, calibration curve, and threshold sensitivity plot.
All plot functions save to a given output directory and return the figure.
"""

from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def plot_roc_curve(
    y_true: np.ndarray,
    prob_dict: dict,
    title: str = "ROC Curves",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot ROC curves for one or more models on the same axes.

    Args:
        y_true:     Ground-truth binary labels.
        prob_dict:  {model_name: (probabilities, color)} mapping.
        title:      Plot title.
        save_path:  If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (probs, color) in prob_dict.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=title)
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    prob_dict: dict,
    title: str = "Precision-Recall Curves",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot Precision-Recall curves for one or more models.

    Args:
        y_true:     Ground-truth binary labels.
        prob_dict:  {model_name: (probabilities, color)} mapping.
        title:      Plot title.
        save_path:  If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (probs, color) in prob_dict.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(rec, prec, color=color, lw=2, label=f"{name} (AP={ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=title)
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    labels: List[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot a labelled confusion matrix heatmap.

    Args:
        y_true:     Ground-truth binary labels.
        y_pred:     Predicted binary labels.
        title:      Plot title.
        labels:     Class names for axis ticks (default: ['Low-Risk', 'High-Risk']).
        save_path:  If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    if labels is None:
        labels = ["Low-Risk", "High-Risk"]
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=labels, yticklabels=labels)
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def bootstrap_auc_comparison(
    y_true: np.ndarray,
    prob1: np.ndarray,
    prob2: np.ndarray,
    n_boot: int = 1000,
    random_state: int = 42,
) -> Tuple[float, float, float, float]:
    """
    Bootstrap-based paired AUC comparison between two models.

    Tests whether the difference in AUC values is likely due to chance.
    Uses a two-sided bootstrap p-value (fraction of bootstrap samples
    where the sign of the difference flips).

    Args:
        y_true:       Ground-truth binary labels.
        prob1:        Predicted probabilities from model 1.
        prob2:        Predicted probabilities from model 2.
        n_boot:       Number of bootstrap resamples.
        random_state: RNG seed for reproducibility.

    Returns:
        Tuple of (mean_diff, p_value, ci_lower, ci_upper).
        mean_diff > 0 means model 1 has higher AUC on average.
    """
    rng    = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    prob1  = np.asarray(prob1)
    prob2  = np.asarray(prob2)
    n      = len(y_true)
    diffs  = []

    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        auc1 = roc_auc_score(y_true[idx], prob1[idx])
        auc2 = roc_auc_score(y_true[idx], prob2[idx])
        diffs.append(auc1 - auc2)

    diffs = np.array(diffs)
    mean_diff = np.mean(diffs)
    p_value   = 2 * min(np.mean(diffs >= 0), np.mean(diffs <= 0))
    ci_lower, ci_upper = np.percentile(diffs, [2.5, 97.5])
    return mean_diff, p_value, ci_lower, ci_upper


def print_classification_report(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float = 0.5,
    X_scaled: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Print a formatted evaluation block and return predicted probabilities.

    Args:
        name:       Model display name.
        model:      Fitted sklearn estimator with predict_proba().
        X_test:     Test feature matrix.
        y_test:     Test labels.
        threshold:  Decision threshold for binary predictions.
        X_scaled:   If provided, use this instead of X_test for prediction
                    (for models requiring StandardScaler input).

    Returns:
        Array of predicted probabilities for the positive class.
    """
    X_input = X_scaled if X_scaled is not None else X_test
    y_prob  = model.predict_proba(X_input)[:, 1]
    y_pred  = (y_prob >= threshold).astype(int)

    print(f"\n{'='*55}")
    print(f"  {name}  (threshold = {threshold})")
    print(f"{'='*55}")
    print(f"  ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"  PR-AUC   : {average_precision_score(y_test, y_prob):.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Low-Risk", "High-Risk"]))
    print("  Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return y_prob


def plot_calibration_curve(
    y_true: np.ndarray,
    prob_dict: dict,
    title: str = "Calibration Curves",
    n_bins: int = 8,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot calibration curves (reliability diagrams) for one or more models.

    A well-calibrated model's curve lies close to the diagonal.

    Args:
        y_true:     Ground-truth binary labels.
        prob_dict:  {model_name: probabilities} mapping.
        title:      Figure suptitle.
        n_bins:     Number of calibration bins.
        save_path:  If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    n = len(prob_dict)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, (name, probs) in zip(axes, prob_dict.items()):
        try:
            frac_pos, mean_pred = calibration_curve(
                y_true, probs, n_bins=n_bins, strategy="quantile"
            )
            ax.plot(mean_pred, frac_pos, "o-", color="#1565C0", lw=2, label=name)
        except Exception:
            ax.text(0.5, 0.5, "Insufficient data\nfor calibration",
                    ha="center", va="center", transform=ax.transAxes)
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        ax.set(xlabel="Mean Predicted Probability",
               ylabel="Fraction of Positives", title=name)
        ax.legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_threshold_sensitivity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str = "Threshold Sensitivity",
    marked_threshold: float = 0.35,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot precision, recall, and F1 as a function of decision threshold.

    Useful for selecting an operating point that balances false positives
    and false negatives for the clinical context.

    Args:
        y_true:            Ground-truth binary labels.
        y_prob:            Predicted probabilities.
        title:             Plot title.
        marked_threshold:  Vertical line marking the chosen threshold.
        save_path:         If provided, save the figure to this path.

    Returns:
        Matplotlib Figure object.
    """
    thresholds = np.linspace(0.1, 0.9, 50)
    recalls, precisions, f1s = [], [], []
    for t in thresholds:
        yp = (y_prob >= t).astype(int)
        recalls.append(recall_score(y_true, yp, zero_division=0))
        precisions.append(precision_score(y_true, yp, zero_division=0))
        f1s.append(f1_score(y_true, yp, zero_division=0))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, recalls,    "#C62828", lw=2, label="Recall")
    ax.plot(thresholds, precisions, "#1565C0", lw=2, label="Precision")
    ax.plot(thresholds, f1s,        "#2E7D32", lw=2, label="F1")
    ax.axvline(marked_threshold, color="k", linestyle="--", alpha=0.7,
               label=f"t={marked_threshold}")
    ax.set(xlabel="Threshold", ylabel="Score", title=title)
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
