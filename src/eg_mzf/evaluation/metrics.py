"""Multilabel metrics and validation threshold selection."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score,
    precision_recall_curve, roc_auc_score,
)

def select_validation_thresholds(labels, probabilities):
    thresholds = np.empty(labels.shape[1], dtype=np.float64)
    for c in range(labels.shape[1]):
        precision, recall, candidates = precision_recall_curve(labels[:, c], probabilities[:, c])
        numerator = 2 * precision[:-1] * recall[:-1]
        denominator = precision[:-1] + recall[:-1]
        f1 = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
        thresholds[c] = candidates[int(np.argmax(f1))]
    return thresholds

def multilabel_metrics(labels, probabilities, thresholds):
    predictions = probabilities >= np.asarray(thresholds).reshape(1, -1)
    per_class = []
    for c in range(labels.shape[1]):
        y = labels[:, c]
        p = predictions[:, c]
        per_class.append({
            "AUROC": float(roc_auc_score(y, probabilities[:, c])),
            "AUPRC": float(average_precision_score(y, probabilities[:, c])),
            "F1": float(f1_score(y, p, zero_division=0)),
            "Accuracy": float(accuracy_score(y, p)),
        })
    return {name + "_macro": float(np.mean([row[name] for row in per_class]))
            for name in ("AUROC", "AUPRC", "F1", "Accuracy")}
