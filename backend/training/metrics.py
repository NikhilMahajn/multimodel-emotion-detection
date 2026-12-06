"""Shared evaluation metrics for the text and voice trainers/evaluators."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from backend.models.text_model import EMOTIONS


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 15) -> float:
    """Expected calibration error over the predicted-class confidence."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        mask = ((confidence >= low) & (confidence <= high)) if i == n_bins - 1 \
            else ((confidence >= low) & (confidence < high))
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def evaluate_probs(probs: np.ndarray, labels: np.ndarray,
                   label_names=EMOTIONS) -> dict:
    """Macro/weighted F1, top-2 accuracy, ECE, per-class metrics and a confusion matrix."""
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    label_names = list(label_names)
    pred = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, pred, labels=list(range(len(label_names))), zero_division=0
    )
    top2 = np.argsort(-probs, axis=1)[:, :2]
    return {
        "macro_f1": round(float(f1_score(labels, pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(labels, pred, average="weighted", zero_division=0)), 4),
        "accuracy": round(float((pred == labels).mean()), 4),
        "top2_accuracy": round(float(np.mean([y in row for y, row in zip(labels, top2)])), 4),
        "ece": round(expected_calibration_error(probs, labels), 4),
        "per_class": {
            emotion: {
                "precision": round(float(precision[i]), 4),
                "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
            for i, emotion in enumerate(label_names)
        },
        "confusion_matrix": confusion_matrix(
            labels, pred, labels=list(range(len(label_names)))
        ).tolist(),
        "predictions": pred.tolist(),
    }


def print_evaluation(labels: np.ndarray, metrics: dict, label_names=EMOTIONS) -> None:
    """Print the classification report and confusion matrix for an ``evaluate_probs`` result."""
    label_names = list(label_names)
    pred = np.asarray(metrics["predictions"])
    print(classification_report(
        labels, pred, labels=list(range(len(label_names))),
        target_names=label_names, digits=3, zero_division=0,
    ))
    print("confusion matrix (rows=gold, cols=pred):")
    print("            " + " ".join(f"{emotion[:7]:>7}" for emotion in label_names))
    for emotion, row in zip(label_names, metrics["confusion_matrix"]):
        print(f"{emotion[:11]:>11} " + " ".join(f"{value:7d}" for value in row))
