"""Metrics, threshold selection and saved evaluation outputs."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from src.config import DISCLAIMER, RESULTS_DIR, TARGET_RECALL, Disease


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "brier": float(brier_score_loss(y_true, proba)),
    }


def choose_threshold(y_true, oof_proba, target_recall: float = TARGET_RECALL) -> float:
    """Highest threshold whose recall still meets the target.

    Pass out-of-fold training predictions only, never test data.
    """
    _, recall, thresholds = precision_recall_curve(y_true, oof_proba)
    return float(thresholds[recall[:-1] >= target_recall].max())


def bootstrap_auc_interval(y_true, proba, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% interval showing how uncertain a small test set makes the ROC-AUC."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y_true), np.asarray(proba)
    scores = []
    while len(scores) < n:
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(y):
            scores.append(roc_auc_score(y[idx], p[idx]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def save_confusion_matrix(y_true, proba, threshold: float, disease: Disease) -> list[list[int]]:
    matrix = confusion_matrix(y_true, np.asarray(proba) >= threshold)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center", fontsize=16,
                color="white" if count > matrix.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No disease", "Disease"],
           yticklabels=["No disease", "Disease"], xlabel="Predicted", ylabel="Actual",
           title=f"{disease.name}: test set")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{disease.key}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return matrix.tolist()


def build_report(disease: Disease, summary: dict) -> str:
    """Plain-text performance report, saved to results/ and downloadable."""
    test, default = summary["test_metrics"], summary["test_metrics_default_threshold"]
    (tn, fp), (fn, tp) = summary["confusion_matrix"]
    low, high = summary["test_auc_interval"]
    lines = [
        f"MediPredict AI - {disease.name} model report",
        "=" * 60,
        f"Dataset:          {disease.source}",
        f"Licence:          {disease.license}",
        f"Population:       {disease.population}",
        f"Rows:             {summary['n_train']} training, {summary['n_test']} test",
        f"Random seed:      {summary['seed']}",
        f"Trained with:     scikit-learn {summary['sklearn_version']}",
        "",
        f"Selected model:   {summary['best_model']}",
        f"Parameters:       {summary['best_params']}",
        "Selected by:      highest mean cross-validated ROC-AUC on training data",
        f"Threshold:        {summary['threshold']:.3f} (highest reaching "
        f"{summary['target_recall']:.0%} recall on out-of-fold training data)",
        "",
        "Cross-validation on training data (tuned models)",
        f"{'Model':<24}{'ROC-AUC':>9}{'+/-':>8}{'Recall':>9}{'Precision':>11}{'F1':>7}",
    ]
    for row in summary["comparison"]:
        if row["stage"] == "tuned":
            lines.append(f"{row['model']:<24}{row['roc_auc']:>9.3f}{row['roc_auc_std']:>8.3f}"
                         f"{row['recall']:>9.3f}{row['precision']:>11.3f}{row['f1']:>7.3f}")
    lines += [
        "",
        "Held-out test set (selected model only, used once)",
        f"{'Metric':<14}{'Chosen threshold':>18}{'Threshold 0.5':>16}",
    ]
    lines += [f"{name:<14}{test[name]:>18.3f}{default[name]:>16.3f}" for name in test]
    lines += [
        f"ROC-AUC 95% interval: {low:.3f} to {high:.3f}",
        f"Confusion matrix: {tp} true positives, {tn} true negatives, "
        f"{fp} false positives, {fn} false negatives",
        "",
        "Brier score measures probability quality; lower is better.",
        "",
        DISCLAIMER,
        "",
    ]
    return "\n".join(lines)
