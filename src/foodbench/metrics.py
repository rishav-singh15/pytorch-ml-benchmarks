"""Classification metrics, computed over all images rather than averaged over batches."""

from __future__ import annotations

import math
import statistics

import torch
import torch.nn.functional as F

from .data import CLASSES


def confusion_matrix(labels: torch.Tensor, predictions: torch.Tensor) -> list[list[int]]:
    """Rows are true classes, columns are predicted classes."""
    k = len(CLASSES)
    return torch.bincount(labels * k + predictions, minlength=k * k).view(k, k).tolist()


def accuracy(matrix: list[list[int]]) -> float:
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    return correct / sum(map(sum, matrix))


def macro_f1(matrix: list[list[int]]) -> float:
    """Unweighted mean of the per-class F1 scores. A class nobody predicts scores zero."""
    scores = []
    for i in range(len(matrix)):
        predicted = sum(row[i] for row in matrix)
        actual = sum(matrix[i])
        scores.append(2 * matrix[i][i] / (predicted + actual) if predicted + actual else 0.0)
    return sum(scores) / len(scores)


def score(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Loss, accuracy, macro F1 and confusion matrix for one split."""
    logits, labels = logits.float().cpu(), labels.cpu()
    matrix = confusion_matrix(labels, logits.argmax(1))
    return {
        "loss": F.cross_entropy(logits, labels).item(),
        "accuracy": accuracy(matrix),
        "macro_f1": macro_f1(matrix),
        "confusion_matrix": matrix,
    }


def mean_std(values: list[float]) -> tuple[float, float | None]:
    """Mean and sample standard deviation (n - 1). One value has no spread to report."""
    spread = statistics.stdev(values) if len(values) > 1 else None
    return statistics.fmean(values), spread


def accuracy_margin(n: int, p: float = 0.5) -> float:
    """Half-width of the 95% interval of an accuracy measured on n images.

    At p = 0.5, the worst case, 750 test images give 0.036: about 3.6 points either way.
    """
    return 1.96 * math.sqrt(p * (1 - p) / n)
