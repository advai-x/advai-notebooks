"""Bounded 3D block masks with original patch indices, not full-video attention masks."""

import math

import torch


def uniform(bounds, generator=None):
    return bounds[0] + float(torch.rand((), generator=generator)) * (bounds[1] - bounds[0])


def sample_masks(batch_size, grid, settings, generator=None):
    temporal, height, width = grid
    total = temporal * height * width
    targets, contexts = [], []
    for _ in range(batch_size):
        for attempt in range(32):
            hidden = torch.zeros(grid, dtype=torch.bool)
            for _ in range(settings.num_blocks):
                area = height * width * uniform(settings.spatial_scale, generator)
                aspect = uniform(settings.aspect_ratio, generator)
                bh = min(height, max(1, round(math.sqrt(area / aspect))))
                bw = min(width, max(1, round(math.sqrt(area * aspect))))
                bt = min(
                    temporal, max(1, round(temporal * uniform(settings.temporal_scale, generator)))
                )
                start = [
                    int(torch.randint(n - b + 1, (), generator=generator))
                    for n, b in zip(grid, (bt, bh, bw))
                ]
                t, h, w = start
                hidden[t : t + bt, h : h + bh, w : w + bw] = True
            target = hidden.flatten().nonzero().flatten()
            context = (~hidden.flatten()).nonzero().flatten()
            if 0 < len(target) < total and len(context):
                break
        else:
            raise ValueError("Block mask settings leave no visible context; reduce scales/blocks")
        targets.append(target)
        contexts.append(context)
    # Equal sequence lengths without padding. The union is always excluded from context;
    # trimming target lists never reveals a predicted patch to the student.
    n_target, n_context = min(map(len, targets)), min(map(len, contexts))
    return (
        torch.stack([x[:n_context] for x in contexts]),
        torch.stack([x[:n_target] for x in targets]),
    )


def gather(tokens, indices):
    return tokens.gather(
        1, indices.to(tokens.device).unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
    )
