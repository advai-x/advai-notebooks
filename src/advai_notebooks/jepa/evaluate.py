"""Single-view held-out clip evaluation, separate from encoder pretraining claims."""

import torch
import torch.nn.functional as F

from advai_notebooks.common.native_training import batches

from .metrics import report


def evaluate(model, prepared, cfg, split="test"):
    rows = prepared[split]
    if not rows:
        raise ValueError("Evaluation split must be nonempty")
    classes = model.settings.classes
    confusion = torch.zeros(len(classes), len(classes), dtype=torch.long)
    total, predictions = 0.0, []
    training = model.model.training
    model.model.eval()
    try:
        with torch.inference_mode():
            for group in batches(rows, cfg.training.batch_size):
                logits = model.logits(group).float()
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite video-classification logits")
                targets = torch.tensor([r["_target"] for r in group], device=model.device)
                total += float(F.cross_entropy(logits, targets, reduction="sum"))
                probabilities = logits.softmax(-1).cpu()
                for row, target, probs in zip(group, targets.cpu().tolist(), probabilities):
                    label = int(probs.argmax())
                    confusion[target, label] += 1
                    predictions.append(
                        {
                            "id": row["id"],
                            "gold": classes[target],
                            "label": classes[label],
                            "probabilities": probs.tolist(),
                        }
                    )
    finally:
        model.model.train(training)
    metrics = report(total, confusion.tolist())
    return {
        "task": "jepa",
        "metric_schema_version": 1,
        "split": split,
        "n_samples": len(rows),
        "metrics": metrics,
        "classes": classes,
        "confusion_matrix": confusion.tolist(),
        "predictions": predictions,
        "metric_records": [
            {
                "name": name,
                "value": value,
                "n": len(rows),
                "group": "overall",
                "direction": "minimize" if name == "nll" else "maximize",
            }
            for name, value in metrics.items()
        ],
        "note": "One deterministic sampled clip per row, not multi-view benchmark evaluation. "
        "Macro F1 includes all configured classes; unsupported classes receive zero.",
    }
