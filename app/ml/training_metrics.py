"""Validation metrics and threshold selection shared by training commands."""

import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve


def binary_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    tn, fp, fn, tp = confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "rows": int(len(labels)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "precision": float(precision), "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
        "accuracy": float((tp + tn) / len(labels)) if len(labels) else None,
        "threshold": float(threshold),
    }


def choose_threshold(labels, scores, max_false_positive_rate=0.02):
    """Maximize validation F1 subject to a false-positive-rate ceiling."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if set(labels) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Threshold selection needs finite scores and both classes.")
    fpr, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    positives = (labels == 1).sum()
    negatives = (labels == 0).sum()
    tp = recall * positives
    fp = fpr * negatives
    fn = positives - tp
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    eligible = np.flatnonzero((fpr <= max_false_positive_rate) & (thresholds >= 0) & (thresholds <= 1))
    if not len(eligible):
        raise ValueError("Candidate cannot meet the validation false-positive ceiling.")
    best = eligible[np.argmax(f1[eligible])]
    return float(thresholds[best])
