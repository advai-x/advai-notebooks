"""Fixed-mask diagnostics, without selecting checkpoints by a moving teacher's loss."""

import hashlib

import torch

from advai_notebooks.common.native_training import batches
from advai_notebooks.common.runtime import amp_context

from .inputs import inputs
from .masking import sample_masks


def evaluate(model, rows, cfg, split="validation"):
    if not rows:
        raise ValueError("Evaluation needs nonempty held-out clips")
    previous = model.student.training
    model.train(False)
    total, targets, feature_n, pooled_n = 0.0, 0, 0, 0
    sums = squares = pooled_sum = pooled_square = None
    try:
        with torch.inference_mode():
            for group in batches(rows, cfg.training.batch_size):
                identity = f"{cfg.evaluation.mask_seed}:{split}:" + ":".join(r["id"] for r in group)
                seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little")
                generator = torch.Generator().manual_seed(seed)
                context, target = sample_masks(len(group), model.grid, cfg.masking, generator)
                pixels = inputs(group, cfg, model.processing, model.device)
                with amp_context(model.device, cfg.runtime.precision):
                    loss, _, expected, features = model.objective(pixels, context, target)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite SSL validation loss")
                n = expected.shape[0] * expected.shape[1]
                total += float(loss) * n
                targets += n
                tokens = features.flatten(0, 1).double().cpu()
                pooled = features.mean(1).double().cpu()
                a, b = tokens.sum(0), tokens.square().sum(0)
                c, d = pooled.sum(0), pooled.square().sum(0)
                sums = a if sums is None else sums + a
                squares = b if squares is None else squares + b
                pooled_sum = c if pooled_sum is None else pooled_sum + c
                pooled_square = d if pooled_square is None else pooled_square + d
                feature_n += len(tokens)
                pooled_n += len(pooled)
    finally:
        model.train(previous)
    return {
        "task": "jepa_pretrain",
        "split": split,
        "n_clips": len(rows),
        "n_target_tokens": targets,
        "latent_l1": total / targets,
        "teacher_feature_std": float(
            (squares / feature_n - (sums / feature_n).square()).clamp_min(0).sqrt().mean()
        ),
        "teacher_pooled_std": float(
            (pooled_square / pooled_n - (pooled_sum / pooled_n).square()).clamp_min(0).sqrt().mean()
        ),
        "note": "Fixed evaluation masks and center windows/crops. Loss targets evolve with EMA; "
        "these diagnostics do not establish downstream quality or rule out every collapse mode.",
    }
