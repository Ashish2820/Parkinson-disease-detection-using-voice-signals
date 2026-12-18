"""Evaluation utilities: metrics + confusion matrix."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    roc_auc_score, average_precision_score
)


def evaluate_predictions(y_true, y_pred, y_proba=None) -> dict:
    """y_proba: optional array of positive-class probabilities (e.g.
    model.predict_proba(X)[:, 1]). Only needed for ROC-AUC/PR-AUC, which are
    threshold-independent and can't be computed from hard predictions alone.
    Specificity needs only y_true/y_pred, so it's always included.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        y_true_arr = np.asarray(y_true)
        # AUC metrics are undefined with only one class present in y_true
        # (can happen on a small/unlucky fold) — report NaN rather than
        # letting sklearn raise, so a single bad fold doesn't crash a sweep.
        if len(np.unique(y_true_arr)) < 2:
            metrics["roc_auc"] = float("nan")
            metrics["pr_auc"] = float("nan")
        else:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
            metrics["pr_auc"] = average_precision_score(y_true, y_proba)
    return metrics


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)
