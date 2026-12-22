"""Strict single-device SSL settings; scratch and domain initialization are explicit."""

import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from advai_notebooks.common.configuration import RuntimeConfig, positive_int, positive_number
from advai_notebooks.common.task_configuration import TrainingSettings


@dataclass
class ModelConfig:
    initialization: str = "scratch"
    id: str | None = None
    revision: str | None = None
    num_frames: int = 4
    crop_size: int = 16
    patch_size: int = 8
    hidden_size: int = 24
    num_hidden_layers: int = 2
    num_attention_heads: int = 2
    pred_hidden_size: int = 24
    pred_num_hidden_layers: int = 1
    pred_num_attention_heads: int = 2
    mlp_ratio: float = 2.0
    drop_path_rate: float = 0.0
    max_weight_memory_gb: float = 0.1


@dataclass
class DataConfig:
    samples: str = "data/sample/jepa/pretrain.jsonl"
    candidate_frames: int = 4
    max_decode_frames: int = 1024
    max_frame_pixels: int = 16_777_216
    max_clip_seconds: float = 30.0


@dataclass
class MaskConfig:
    num_blocks: int = 2
    spatial_scale: list[float] = field(default_factory=lambda: [0.25, 0.5])
    temporal_scale: list[float] = field(default_factory=lambda: [0.5, 1.0])
    aspect_ratio: list[float] = field(default_factory=lambda: [0.5, 2.0])


@dataclass
class AugmentationConfig:
    crop_scale: list[float] = field(default_factory=lambda: [0.6, 1.0])
    aspect_ratio: list[float] = field(default_factory=lambda: [0.75, 4 / 3])
    horizontal_flip: float = 0.5


@dataclass
class TrainingConfig(TrainingSettings):
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1
    ema_start: float = 0.996
    ema_end: float = 1.0
    gradient_checkpointing: bool = False


@dataclass
class EvaluationConfig:
    mask_seed: int = 1729


@dataclass
class Config:
    root: Path
    output_dir: str = "outputs/jepa/pretrain/smoke"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    masking: MaskConfig = field(default_factory=MaskConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def path(self, value):
        path = Path(value).expanduser()
        return (path if path.is_absolute() else self.root / path).resolve()

    def to_dict(self):
        value = asdict(self)
        value["root"] = str(self.root)
        return value


def interval(name, values, upper=None):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{name} must be a two-number interval")
    for value in values:
        positive_number(name, value)
    if values[0] > values[1] or (upper is not None and values[1] > upper):
        raise ValueError(f"Invalid {name} interval")


def validate_config(cfg):
    m, d, t, r = cfg.model, cfg.data, cfg.training, cfg.runtime
    if m.initialization not in {"scratch", "pretrained"}:
        raise ValueError("initialization must be scratch or pretrained")
    if m.initialization == "scratch" and (m.id is not None or m.revision is not None):
        raise ValueError("Scratch initialization uses architecture fields, with no id/revision")
    if m.initialization == "pretrained" and (not isinstance(m.id, str) or not m.id.strip()):
        raise ValueError("Pretrained initialization requires a native model/bundle id")
    if m.revision is not None and (
        not isinstance(m.revision, str) or not re.fullmatch(r"[0-9a-f]{40}", m.revision)
    ):
        raise ValueError("Pin an immutable lowercase 40-character revision SHA")
    for name in (
        "num_frames",
        "crop_size",
        "patch_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "pred_hidden_size",
        "pred_num_hidden_layers",
        "pred_num_attention_heads",
    ):
        positive_int(name, getattr(m, name))
    if m.num_frames < 2 or m.num_frames % 2:
        raise ValueError("num_frames must be even and at least two")
    if m.crop_size % m.patch_size or m.crop_size // m.patch_size < 2:
        raise ValueError("crop_size requires a divisible grid of at least 2x2 patches")
    for width, heads in (
        (m.hidden_size, m.num_attention_heads),
        (m.pred_hidden_size, m.pred_num_attention_heads),
    ):
        if width % heads or width // heads < 6:
            raise ValueError("Native RoPE requires divisible heads with at least six dimensions")
    positive_number("mlp_ratio", m.mlp_ratio)
    positive_number("max_weight_memory_gb", m.max_weight_memory_gb)
    for name, value in (
        ("drop_path_rate", m.drop_path_rate),
        ("horizontal_flip", cfg.augmentation.horizontal_flip),
        ("min_lr_ratio", t.min_lr_ratio),
        ("ema_start", t.ema_start),
        ("ema_end", t.ema_end),
    ):
        positive_number(name, value, allow_zero=True)
        if value > 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if m.drop_path_rate == 1 or t.ema_start > t.ema_end:
        raise ValueError("Invalid stochastic depth or EMA range")
    for key in ("epochs", "batch_size", "gradient_accumulation"):
        positive_int(key, getattr(t, key))
    if type(t.warmup_steps) is not int or t.warmup_steps < 0:
        raise ValueError("warmup_steps must be a nonnegative integer")
    for name in ("learning_rate", "max_grad_norm"):
        positive_number(name, getattr(t, name))
    positive_number("weight_decay", t.weight_decay, allow_zero=True)
    if t.optimizer not in {"adamw", "adam"} or type(t.gradient_checkpointing) is not bool:
        raise ValueError("Invalid optimizer or gradient_checkpointing")
    for value in (t.seed, cfg.evaluation.mask_seed):
        if type(value) is not int or not 0 <= value < 2**32:
            raise ValueError("Seeds must be integers in [0, 2**32)")
    positive_int("num_threads", r.num_threads)
    if r.device not in {"auto", "cpu", "cuda", "mps"} or r.precision not in {"fp32", "bf16"}:
        raise ValueError("Pretraining supports fp32 or CUDA bf16 on a single device")
    if r.precision == "bf16" and r.device not in {"cuda", "auto"}:
        raise ValueError("bf16 requires CUDA")
    for name in ("samples",):
        if not isinstance(getattr(d, name), str) or not getattr(d, name).strip():
            raise ValueError("data.samples must be nonempty")
    if not isinstance(cfg.output_dir, str) or not cfg.output_dir.strip():
        raise ValueError("output_dir must be nonempty")
    for name in ("candidate_frames", "max_decode_frames", "max_frame_pixels"):
        positive_int(name, getattr(d, name))
    positive_number("max_clip_seconds", d.max_clip_seconds)
    if not m.num_frames <= d.candidate_frames <= d.max_decode_frames:
        raise ValueError("Require num_frames <= candidate_frames <= max_decode_frames")
    positive_int("num_blocks", cfg.masking.num_blocks)
    interval("spatial_scale", cfg.masking.spatial_scale, 1)
    interval("temporal_scale", cfg.masking.temporal_scale, 1)
    interval("mask aspect_ratio", cfg.masking.aspect_ratio)
    interval("crop_scale", cfg.augmentation.crop_scale, 1)
    interval("crop aspect_ratio", cfg.augmentation.aspect_ratio)


def load_config(path, root=None):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    sections = {
        "model": ModelConfig,
        "data": DataConfig,
        "masking": MaskConfig,
        "augmentation": AugmentationConfig,
        "training": TrainingConfig,
        "runtime": RuntimeConfig,
        "evaluation": EvaluationConfig,
    }
    if not isinstance(raw, dict) or set(raw) - (set(sections) | {"output_dir"}):
        raise ValueError("Unknown pretraining configuration sections")
    values = {}
    for name, cls in sections.items():
        section = raw.get(name, {})
        if not isinstance(section, dict) or set(section) - {f.name for f in fields(cls)}:
            raise ValueError(f"Unknown pretraining {name} fields")
        values[name] = cls(**section)
    base = (
        Path(root).resolve()
        if root
        else next((p for p in path.parents if (p / "pyproject.toml").is_file()), path.parent)
    )
    cfg = Config(base, raw.get("output_dir", "outputs/jepa/pretrain/smoke"), **values)
    validate_config(cfg)
    return cfg
