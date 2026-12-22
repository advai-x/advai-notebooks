"""One spatial transform per video; training windows vary, evaluation is deterministic."""

import math

import numpy as np
import torch
from PIL import Image, ImageOps

from advai_notebooks.jepa.media import read_clip

from .masking import uniform


def spatial_crop(size, settings):
    width, height = size
    for _ in range(10):
        area = width * height * uniform(settings.crop_scale)
        aspect = math.exp(uniform([math.log(x) for x in settings.aspect_ratio]))
        w, h = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
        if 0 < w <= width and 0 < h <= height:
            x, y = int(torch.randint(width - w + 1, ())), int(torch.randint(height - h + 1, ()))
            return x, y, x + w, y + h
    aspect = min(settings.aspect_ratio[1], max(settings.aspect_ratio[0], width / height))
    w, h = (
        (width, round(width / aspect))
        if width / height < aspect
        else (round(height * aspect), height)
    )
    x, y = (width - w) // 2, (height - h) // 2
    return x, y, x + w, y + h


def inputs(rows, cfg, processing, device, training=False):
    clips = []
    crop = cfg.model.crop_size
    for row in rows:
        frames = read_clip(row)
        extra = len(frames) - cfg.model.num_frames
        start = int(torch.randint(extra + 1, ())) if training else extra // 2
        frames = frames[start : start + cfg.model.num_frames]
        box = spatial_crop(frames[0].size, cfg.augmentation) if training else None
        flip = training and float(torch.rand(())) < cfg.augmentation.horizontal_flip
        pixels = []
        for frame in frames:
            if training:
                frame = frame.crop(box).resize((crop, crop), Image.Resampling.BILINEAR)
                if flip:
                    frame = ImageOps.mirror(frame)
            else:
                w, h = frame.size
                shortest = processing["resize_shortest"]
                size = (
                    (shortest, int(h * shortest / w))
                    if w <= h
                    else (int(w * shortest / h), shortest)
                )
                frame = frame.resize(size, Image.Resampling.BILINEAR)
                left, top = round((size[0] - crop) / 2), round((size[1] - crop) / 2)
                frame = frame.crop((left, top, left + crop, top + crop))
            pixels.append(torch.from_numpy(np.asarray(frame).copy()).permute(2, 0, 1).float() / 255)
        clips.append(torch.stack(pixels))
    value = torch.stack(clips).to(device)
    mean = value.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = value.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    return (value - mean) / std
