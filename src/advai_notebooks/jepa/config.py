"""Explicit clip, label and encoder-update contracts; no self-supervised objective."""

import re
from dataclasses import dataclass, field

from advai_notebooks.common.configuration import RuntimeConfig, positive_int, positive_number
from advai_notebooks.common.task_configuration import TrainingSettings, load_task


@dataclass
class ModelConfig:
    backend: str = "vjepa2"
    id: str = "tiny"
    revision: str | None = None
    checkpoint_sha256: str | None = None
    num_frames: int = 4
    crop_size: int = 16
    head: str = "linear"
    head_num_heads: int = 2
    classes: list[str] = field(default_factory=lambda: ["left", "right"])
    max_weight_memory_gb: float = 2.0


@dataclass
class DataConfig:
    samples: str = "data/sample/jepa/clips.jsonl"
    cache_features: bool = False
    cache_dir: str = "outputs/jepa/feature-cache"
    max_decode_frames: int = 1024
    max_frame_pixels: int = 16_777_216
    max_clip_seconds: float = 30.0


@dataclass
class TrainingConfig(TrainingSettings):
    mode: str = "probe"
    last_blocks: int = 1
    gradient_checkpointing: bool = False


@dataclass
class EvaluationConfig:
    selection_metric: str = "nll"


def validate_config(cfg):
    m, d, t = cfg.model, cfg.data, cfg.training
    if not isinstance(m.backend, str) or m.backend not in {"vjepa2", "vjepa2_1"}:
        raise ValueError("backend must be vjepa2 or vjepa2_1")
    if not isinstance(m.id, str) or not m.id.strip():
        raise ValueError("model.id must be nonempty")
    if m.revision is not None and (
        not isinstance(m.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", m.revision)
    ):
        raise ValueError("revision must be an immutable 40-character lowercase commit SHA")
    if m.checkpoint_sha256 is not None and (
        not isinstance(m.checkpoint_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", m.checkpoint_sha256)
    ):
        raise ValueError("checkpoint_sha256 must be 64 lowercase hexadecimal characters")
    for name in ("num_frames", "crop_size", "head_num_heads"):
        positive_int(name, getattr(m, name))
    if m.num_frames < 2 or m.num_frames % 2:
        raise ValueError("num_frames must be even and at least two; no temporal padding")
    if m.crop_size < 16 or m.crop_size % 8:
        raise ValueError("crop_size must be a multiple of eight and at least 16")
    if m.backend == "vjepa2_1" and (m.crop_size < 32 or m.crop_size % 16):
        raise ValueError("V-JEPA 2.1 requires a multiple-of-16 crop with at least a 2x2 patch grid")
    if not isinstance(m.head, str) or m.head not in {"linear", "attentive"}:
        raise ValueError("head must be linear or attentive")
    if (
        not isinstance(m.classes, list)
        or len(m.classes) < 2
        or any(not isinstance(x, str) or not x.strip() for x in m.classes)
        or len(set(m.classes)) != len(m.classes)
    ):
        raise ValueError("classes must contain at least two distinct nonempty label names")
    positive_number("max_weight_memory_gb", m.max_weight_memory_gb)
    if not isinstance(t.mode, str) or t.mode not in {"probe", "last_blocks", "full"}:
        raise ValueError("mode must be probe, last_blocks or full; LoRA is not implemented")
    positive_int("last_blocks", t.last_blocks)
    if type(t.gradient_checkpointing) is not bool or type(d.cache_features) is not bool:
        raise ValueError("gradient_checkpointing and cache_features must be boolean")
    if d.cache_features and t.mode != "probe":
        raise ValueError("Feature caching is only valid with a frozen probe encoder")
    if not isinstance(d.cache_dir, str) or not d.cache_dir.strip():
        raise ValueError("cache_dir must be nonempty")
    for name in ("max_decode_frames", "max_frame_pixels"):
        positive_int(name, getattr(d, name))
    positive_number("max_clip_seconds", d.max_clip_seconds)
    if d.max_decode_frames < m.num_frames:
        raise ValueError("max_decode_frames cannot be smaller than num_frames")
    if cfg.evaluation.selection_metric != "nll":
        raise ValueError("JEPA supervised checkpoint selection minimizes validation nll")


def load_config(path, root=None):
    return load_task(
        path,
        "jepa",
        {
            "model": ModelConfig,
            "data": DataConfig,
            "training": TrainingConfig,
            "runtime": RuntimeConfig,
            "evaluation": EvaluationConfig,
        },
        validate_config,
        root,
    )
