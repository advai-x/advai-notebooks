"""Clip-weighted NLL, top-1 accuracy and macro F1 over configured classes."""

import math


def report(total_nll, confusion):
    count = sum(sum(row) for row in confusion)
    if not count or not math.isfinite(total_nll):
        raise ValueError("Evaluation requires nonempty finite clip statistics")
    f1 = []
    for i, row in enumerate(confusion):
        denominator = sum(row) + sum(values[i] for values in confusion)
        f1.append(2 * row[i] / denominator if denominator else 0.0)
    return {
        "nll": total_nll / count,
        "accuracy": sum(row[i] for i, row in enumerate(confusion)) / count,
        "macro_f1": sum(f1) / len(f1),
    }
