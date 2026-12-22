"""Native HF V-JEPA 2 blocks, with context removal BEFORE student self-attention."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, VJEPA2Config, VJEPA2Model

from advai_notebooks.common.artifacts import write_json
from advai_notebooks.jepa import backbones

from .config import ModelConfig
from .masking import gather


def strict_native(identifier, **options):
    model, info = VJEPA2Model.from_pretrained(
        identifier,
        output_loading_info=True,
        dtype=torch.float32,
        trust_remote_code=False,
        **options,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(
            "SSL initialization requires complete native encoder AND predictor weights"
        )
    return model


def weight_budget(config, limit):
    with torch.device("meta"):
        model = VJEPA2Model(config)
    size = 4 * (
        sum(p.numel() for p in model.parameters())
        + sum(p.numel() for p in model.encoder.parameters())
    )
    if size / 1e9 > limit:
        raise ValueError(
            "Student + predictor + EMA teacher fp32 weights exceed max_weight_memory_gb; "
            "gradients, optimizer, activations and export staging need additional memory"
        )


class PretrainModel:
    def __init__(self, settings, device="cpu", root=None, gradient_checkpointing=False):
        self.settings = deepcopy(settings)
        self.device = torch.device(device)
        self.gradient_checkpointing = gradient_checkpointing
        source_path = Path(settings.id or ".").expanduser()
        if not source_path.is_absolute():
            source_path = Path(root or ".") / source_path
        if (
            settings.initialization == "pretrained"
            and (source_path / "pretrain_metadata.json").is_file()
        ):
            previous = self.load(source_path, device, settings.max_weight_memory_gb)
            if any(
                getattr(previous.settings, f) != getattr(settings, f)
                for f in ("crop_size", "num_frames")
            ):
                raise ValueError("Bundle continuation requires matching crop_size and num_frames")
            self.student, self.teacher, self.processing = (
                previous.student,
                previous.teacher,
                previous.processing,
            )
            self.source = {
                "initialization": "complete SSL bundle, student/predictor/teacher preserved",
                "id": str(source_path.resolve()),
                "student_sha256": backbones.file_hash(source_path / "student/model.safetensors"),
                "teacher_sha256": backbones.file_hash(source_path / "teacher.safetensors"),
            }
        elif settings.initialization == "scratch":
            names = (
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "patch_size",
                "pred_hidden_size",
                "pred_num_hidden_layers",
                "pred_num_attention_heads",
                "mlp_ratio",
                "drop_path_rate",
            )
            config = VJEPA2Config(
                **{n: getattr(settings, n) for n in names},
                crop_size=settings.crop_size,
                frames_per_clip=settings.num_frames,
                tubelet_size=2,
                pred_num_mask_tokens=2,
            )
            weight_budget(config, settings.max_weight_memory_gb)
            self.student = VJEPA2Model(config)
            self.teacher = deepcopy(self.student.encoder)
            self.processing = {
                "crop_size": settings.crop_size,
                "resize_shortest": settings.crop_size + 2,
            }
            self.source = {
                "initialization": "random native V-JEPA 2 student and predictor; teacher copied from student"
            }
        else:
            local = source_path.is_dir()
            identifier = str(source_path) if local else settings.id
            if not local and settings.revision is None:
                raise ValueError("Pin the immutable Hub revision for pretrained initialization")
            config = AutoConfig.from_pretrained(
                identifier, revision=settings.revision, trust_remote_code=False
            )
            if (
                config.model_type != "vjepa2"
                or config.crop_size != settings.crop_size
                or config.tubelet_size != 2
            ):
                raise ValueError("Expected matching native V-JEPA 2 crop and tubelet size")
            weight_budget(config, settings.max_weight_memory_gb)
            self.student = strict_native(
                identifier, revision=settings.revision, local_files_only=local
            )
            self.teacher = deepcopy(self.student.encoder)
            # Read the same pinned checkpoint policy as supervised JEPA, without loading another model.
            if local and (source_path / "processing.json").is_file():
                self.processing = json.loads((source_path / "processing.json").read_text())
            else:
                from huggingface_hub import hf_hub_download

                path = (
                    source_path / "video_preprocessor_config.json"
                    if local
                    else Path(
                        hf_hub_download(
                            identifier, "video_preprocessor_config.json", revision=settings.revision
                        )
                    )
                )
                raw = json.loads(path.read_text())
                if (
                    raw.get("image_mean") != [0.485, 0.456, 0.406]
                    or raw.get("image_std") != [0.229, 0.224, 0.225]
                    or raw.get("resample") != 2
                    or not raw.get("do_center_crop")
                ):
                    raise ValueError("Unsupported native preprocessing policy")
                self.processing = {
                    "crop_size": settings.crop_size,
                    "resize_shortest": raw["size"]["shortest_edge"],
                }
            self.source = {
                "initialization": "native encoder and predictor; teacher copied from encoder",
                "id": identifier,
                "revision": settings.revision,
            }
            if local:
                self.source["weight_files"] = {
                    p.name: backbones.file_hash(p)
                    for p in sorted(source_path.glob("*.safetensors"))
                }
        self._finish()

    def _finish(self):
        config = self.student.config
        if (
            config.model_type != "vjepa2"
            or config.tubelet_size != 2
            or config.crop_size != self.settings.crop_size
        ):
            raise ValueError("Incompatible native encoder semantics")
        if (
            set(self.processing) != {"crop_size", "resize_shortest"}
            or self.processing["crop_size"] != self.settings.crop_size
            or type(self.processing["resize_shortest"]) is not int
            or self.processing["resize_shortest"] < self.settings.crop_size
        ):
            raise ValueError("Invalid native preprocessing policy")
        patch = config.patch_size
        if self.settings.crop_size % patch or self.settings.crop_size // patch < 2:
            raise ValueError("Native model needs a divisible spatial grid of at least 2x2")
        self.grid = (
            self.settings.num_frames // 2,
            self.settings.crop_size // patch,
            self.settings.crop_size // patch,
        )
        self.student.to(self.device).requires_grad_(True)
        # The native predictor selects mask_index=1 modulo num_mask_tokens. Its token
        # bank is a single Parameter, not separately freezable leaf parameters.
        self.teacher.to(self.device).requires_grad_(False).eval()
        self.student.gradient_checkpointing_disable()

    def train(self, mode=True):
        self.student.train(mode)
        self.teacher.eval()

    def context_features(self, pixels, context):
        encoder = self.student.encoder
        # Patch embedding is nonoverlapping; hidden patches never reach any student attention layer.
        hidden = gather(encoder.embeddings(pixels), context)
        for layer in encoder.layer:
            if self.gradient_checkpointing and self.student.training:
                hidden = checkpoint(layer, hidden, context, use_reentrant=False)[0]
            else:
                hidden = layer(hidden, context)[0]
        return encoder.layernorm(hidden)

    def predict_targets(self, pixels, context, target):
        context, target = context.to(self.device), target.to(self.device)
        hidden = self.context_features(pixels, context)
        # Native predictor gathers context positions itself. Scatter only already-masked features;
        # the zeros at hidden positions cannot carry pixel information.
        total = self.grid[0] * self.grid[1] * self.grid[2]
        full = hidden.new_zeros((hidden.shape[0], total, hidden.shape[-1]))
        full = full.scatter(1, context.unsqueeze(-1).expand_as(hidden), hidden)
        predictor = self.student.predictor
        if self.gradient_checkpointing and self.student.training:
            return checkpoint(
                lambda x: predictor(x, [context], [target]).last_hidden_state,
                full,
                use_reentrant=False,
            )
        return predictor(full, [context], [target]).last_hidden_state

    def objective(self, pixels, context, target):
        prediction = self.predict_targets(pixels, context, target).float()
        with torch.no_grad():
            features = self.teacher(pixels).last_hidden_state.float()
            features = F.layer_norm(features, (features.shape[-1],))
            expected = gather(features, target)
        value = F.l1_loss(prediction, expected)
        return value, prediction, expected, features

    @torch.no_grad()
    def update_teacher(self, momentum):
        for teacher, student in zip(
            self.teacher.parameters(), self.student.encoder.parameters(), strict=True
        ):
            teacher.mul_(momentum).add_(student.detach(), alpha=1 - momentum)
        for teacher, student in zip(
            self.teacher.buffers(), self.student.encoder.buffers(), strict=True
        ):
            teacher.copy_(student)

    def inventory(self):
        return {
            "student_encoder": sum(p.numel() for p in self.student.encoder.parameters()),
            "predictor": sum(p.numel() for p in self.student.predictor.parameters()),
            "ema_teacher": sum(p.numel() for p in self.teacher.parameters()),
            "trainable": sum(p.numel() for p in self.student.parameters() if p.requires_grad),
            "teacher_trainable": sum(
                p.numel() for p in self.teacher.parameters() if p.requires_grad
            ),
        }

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.student.save_pretrained(path / "student", safe_serialization=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.teacher.state_dict().items()},
            path / "teacher.safetensors",
        )
        write_json(
            path / "pretrain_metadata.json",
            {
                "kind": "jepa_pretrain",
                "schema_version": 1,
                "model": asdict(self.settings),
                "processing": self.processing,
                "source": self.source,
                "objective": "V-JEPA 2 masked latent L1 prediction with an EMA teacher",
                "inventory": self.inventory(),
            },
        )
        return path

    @classmethod
    def load(cls, path, device="cpu", max_weight_memory_gb=None):
        path = Path(path)
        meta = json.loads((path / "pretrain_metadata.json").read_text())
        if meta.get("kind") != "jepa_pretrain" or meta.get("schema_version") != 1:
            raise ValueError("Not a supported V-JEPA 2 SSL bundle")
        obj = cls.__new__(cls)
        obj.settings = ModelConfig(**meta["model"])
        obj.device, obj.source, obj.processing = (
            torch.device(device),
            meta["source"],
            meta["processing"],
        )
        config = VJEPA2Config.from_pretrained(path / "student", local_files_only=True)
        weight_budget(config, max_weight_memory_gb or obj.settings.max_weight_memory_gb)
        obj.student = strict_native(path / "student", local_files_only=True)
        obj.teacher = deepcopy(obj.student.encoder)
        obj.teacher.load_state_dict(load_file(path / "teacher.safetensors"), strict=True)
        obj.gradient_checkpointing = False
        obj._finish()
        obj.train(False)
        return obj

    def export_encoder(self, path, which="teacher"):
        if which not in {"teacher", "student"}:
            raise ValueError("Export teacher or student explicitly")
        path = Path(path)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError("Native export destination must be new or empty")
        weights = {k: v.detach().cpu() for k, v in self.student.state_dict().items()}
        if which == "teacher":
            weights.update(
                {"encoder." + k: v.detach().cpu() for k, v in self.teacher.state_dict().items()}
            )
        self.student.save_pretrained(path, state_dict=weights, safe_serialization=True)
        write_json(path / "processing.json", self.processing)
        write_json(
            path / "pretrain_source.json",
            {
                "kind": "jepa_pretrain_encoder",
                "encoder": which,
                "num_frames": self.settings.num_frames,
                "source": self.source,
                "predictor": "trained student predictor retained for native compatibility",
                "note": "No classification head or labels. This is initialization, not optimizer-state resume.",
            },
        )
        return path
