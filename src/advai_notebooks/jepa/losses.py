"""Supervised clip classification only; never a masked-latent JEPA loss."""

import torch
import torch.nn.functional as F


def loss(model, rows):
    targets = torch.tensor([row["_target"] for row in rows], dtype=torch.long, device=model.device)
    return F.cross_entropy(model.logits(rows).float(), targets)
