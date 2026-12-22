"""Native video features with explicit probe, last-block and full update policies."""

import hashlib
import importlib.metadata
import json
import tempfile
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from advai_notebooks.common.artifacts import digest, write_json
from advai_notebooks.common.hub import resolve_export
from advai_notebooks.common.provenance import source_fingerprint

from . import backbones
from .config import ModelConfig, TrainingConfig
from .media import inspect_clip, read_clip


class ClassificationHead(torch.nn.Module):
    def __init__(self, width, settings):
        super().__init__()
        self.kind = settings.head
        self.norm = torch.nn.LayerNorm(width)
        if self.kind == "attentive":
            if width % settings.head_num_heads:
                raise ValueError("head_num_heads must divide the encoder feature width")
            self.query = torch.nn.Parameter(torch.randn(1, 1, width) * 0.02)
            self.attention = torch.nn.MultiheadAttention(
                width, settings.head_num_heads, batch_first=True
            )
        self.classifier = torch.nn.Linear(width, len(settings.classes))

    def forward(self, features):
        if self.kind == "attentive":
            features = self.norm(features)
            query = self.query.expand(features.shape[0], -1, -1)
            pooled = self.attention(query, features, features, need_weights=False)[0][:, 0]
        else:
            pooled = self.norm(features.mean(dim=1))
        return self.classifier(pooled)


class Classifier(torch.nn.Module):
    def __init__(self, encoder, settings, plan, processing):
        super().__init__()
        self.encoder, self.settings, self.plan, self.processing = (
            encoder,
            settings,
            plan,
            processing,
        )
        width = encoder.config.hidden_size if settings.backend == "vjepa2" else encoder.embed_dim
        self.head = ClassificationHead(width, settings)
        self.apply_policy()

    @property
    def blocks(self):
        return (
            self.encoder.encoder.layer if self.settings.backend == "vjepa2" else self.encoder.blocks
        )

    def apply_policy(self):
        if self.plan.last_blocks > len(self.blocks):
            raise ValueError("last_blocks exceeds native encoder depth")
        self.encoder.requires_grad_(self.plan.mode == "full")
        if self.plan.mode == "last_blocks":
            for block in self.blocks[-self.plan.last_blocks :]:
                block.requires_grad_(True)
            norm = (
                self.encoder.encoder.layernorm
                if self.settings.backend == "vjepa2"
                else self.encoder.norms_block[-1]
            )
            norm.requires_grad_(True)
        if self.settings.backend == "vjepa2":
            self.encoder.predictor.requires_grad_(False)
            if self.plan.gradient_checkpointing:
                self.encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                self.encoder.gradient_checkpointing_disable()
        else:
            # This task uses final-layer video features, not image tokenizers or SSL readouts.
            self.encoder.patch_embed_img.requires_grad_(False)
            self.encoder.img_mod_embed.requires_grad_(False)
            for norm in self.encoder.norms_block[:-1]:
                norm.requires_grad_(False)
            self.encoder.use_activation_checkpointing = self.plan.gradient_checkpointing
        self.head.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        if self.plan.mode != "full":
            self.encoder.eval()
            if self.plan.mode == "last_blocks":
                for block in self.blocks[-self.plan.last_blocks :]:
                    block.train(mode)
        return self

    def features(self, pixels):
        if self.settings.backend == "vjepa2":
            return self.encoder.get_vision_features(pixels)
        return self.encoder(pixels.permute(0, 2, 1, 3, 4))

    def forward(self, pixels=None, features=None):
        if features is None:
            if self.plan.mode == "probe":
                with torch.no_grad():
                    features = self.features(pixels)
            else:
                features = self.features(pixels)
        elif self.plan.mode != "probe":
            raise ValueError("Cached features cannot train an encoder")
        return self.head(features)


class JEPAModel:
    def __init__(self, settings=None, device="cpu", root=None, training=None):
        self.settings = deepcopy(settings or ModelConfig())
        self.training_settings = deepcopy(training or TrainingConfig())
        self.device = torch.device(device)
        local = Path(self.settings.id).expanduser()
        if not local.is_absolute():
            local = Path(root or ".") / local
        if local.is_dir() and (local / "advai_metadata.json").is_file():
            loaded = self.load(local, self.device, trainable=True)
            for field in (
                "backend",
                "classes",
                "num_frames",
                "crop_size",
                "head",
                "head_num_heads",
            ):
                if getattr(loaded.settings, field) != getattr(self.settings, field):
                    raise ValueError(
                        "Classifier initialization requires matching labels, head and clip semantics; "
                        "use encoder/ explicitly when creating a new head"
                    )
            self.encoder_config, self.processing, self.model = (
                loaded.encoder_config,
                loaded.processing,
                loaded.model,
            )
            self.source = {
                "id": str(local.resolve()),
                "random": loaded.source.get("random"),
                "initialization": "complete supervised export including head",
                "encoder_sha256": backbones.file_hash(local / "encoder/model.safetensors"),
                "head_sha256": backbones.file_hash(local / "head.safetensors"),
            }
            self.model.settings, self.model.plan = self.settings, self.training_settings
            self.model.apply_policy()
            return
        encoder, self.encoder_config, self.processing, self.source = backbones.initialize(
            self.settings, root
        )
        self._check_processing()
        self.model = Classifier(encoder, self.settings, self.training_settings, self.processing).to(
            self.device
        )

    def _check_processing(self):
        if (
            set(self.processing) != {"crop_size", "resize_shortest"}
            or self.processing["crop_size"] != self.settings.crop_size
            or type(self.processing["resize_shortest"]) is not int
            or self.processing["resize_shortest"] < self.settings.crop_size
        ):
            raise ValueError("Invalid serialized preprocessing policy")

    def inputs(self, rows):
        clips = []
        crop, shortest = self.processing["crop_size"], self.processing["resize_shortest"]
        for row in rows:
            frames = read_clip(row)
            pixels = []
            for frame in frames:
                w, h = frame.size
                if w <= h:
                    size = (shortest, int(h * shortest / w))
                else:
                    size = (int(w * shortest / h), shortest)
                frame = frame.resize(size, resample=Image.Resampling.BILINEAR)
                left, top = round((size[0] - crop) / 2), round((size[1] - crop) / 2)
                array = np.asarray(frame.crop((left, top, left + crop, top + crop))).copy()
                pixels.append(torch.from_numpy(array).permute(2, 0, 1).float() / 255)
            clips.append(torch.stack(pixels))
        result = torch.stack(clips).to(self.device)
        mean = result.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
        std = result.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
        return (result - mean) / std

    def logits(self, rows):
        if all("_feature_file" in row for row in rows):
            features = torch.stack(
                [load_file(row["_feature_file"])["features"] for row in rows]
            ).to(self.device)
            return self.model(features=features)
        if any("_feature_file" in row for row in rows):
            raise ValueError("A batch cannot mix cached and uncached feature representations")
        return self.model(pixels=self.inputs(rows))

    def loss_weight(self, rows):
        return len(rows)

    def cache_features(self, prepared, directory):
        if self.training_settings.mode != "probe":
            raise ValueError("Frozen features are only valid for probe training")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha256()
        for name, value in self.model.encoder.state_dict().items():
            fingerprint.update(name.encode())
            fingerprint.update(value.detach().cpu().contiguous().numpy().tobytes())
        namespace = digest(
            {
                "weights": fingerprint.hexdigest(),
                "processing": self.processing,
                "frames": self.settings.num_frames,
                "backend": self.settings.backend,
                "representation": "mean-pooled" if self.settings.head == "linear" else "tokens",
                "code": source_fingerprint("jepa"),
                "packages": {
                    name: importlib.metadata.version(name)
                    for name in ("torch", "transformers", "Pillow", "timm")
                },
            }
        )
        self.model.eval()
        with torch.no_grad():
            for values in prepared.values():
                for row in values:
                    key = digest({"encoder": namespace, "sample": row["_sample_hash"]})
                    path = directory / f"{key}.safetensors"
                    # Derivation-only caches are immutable and never inference assets.
                    if not path.exists():
                        features = (
                            self.model.features(self.inputs([row]))[0].detach().cpu().contiguous()
                        )
                        if self.settings.head == "linear":
                            features = features.mean(0, keepdim=True)
                        with tempfile.TemporaryDirectory(
                            prefix=".feature-", dir=directory
                        ) as temporary:
                            staging = Path(temporary) / "features.safetensors"
                            save_file(
                                {"features": features},
                                staging,
                                metadata={"namespace": namespace, "sample": row["_sample_hash"]},
                            )
                            staging.replace(path)
                    with safe_open(path, framework="pt") as handle:
                        if handle.metadata() != {
                            "namespace": namespace,
                            "sample": row["_sample_hash"],
                        }:
                            raise ValueError(
                                "Feature cache provenance mismatch; choose a clean cache directory"
                            )
                        features = handle.get_tensor("features")
                    expected_width = self.model.head.classifier.in_features
                    patch = self.encoder_config["patch_size"]
                    expected_tokens = (
                        1
                        if self.settings.head == "linear"
                        else (
                            self.settings.num_frames // 2 * (self.settings.crop_size // patch) ** 2
                        )
                    )
                    if (
                        features.shape != (expected_tokens, expected_width)
                        or not torch.isfinite(features).all()
                    ):
                        raise ValueError("Invalid frozen feature cache tensor")
                    row["_feature_file"] = str(path)

    def inventory(self):
        return {
            "backend": self.settings.backend,
            "mode": self.training_settings.mode,
            "head": self.settings.head,
            "total_parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            ),
            "trainable_encoder_parameters": sum(
                p.numel() for p in self.model.encoder.parameters() if p.requires_grad
            ),
            "trainable_head_parameters": sum(
                p.numel() for p in self.model.head.parameters() if p.requires_grad
            ),
            "note": "Actual parameter counts, not peak memory. V-JEPA 2 retains a frozen unused predictor for native compatibility.",
        }

    def prepare_request(self, request):
        from .config import DataConfig

        if not isinstance(request, dict) or not isinstance(request.get("root", "."), str):
            raise ValueError("Inference request must be an object with an optional local root")
        return {
            **request,
            **inspect_clip(
                request, request.get("root", "."), self.settings.num_frames, DataConfig()
            ),
        }

    def extract(self, request):
        row = self.prepare_request(request)
        self.model.eval()
        with torch.inference_mode():
            features = self.model.features(self.inputs([row]))[0]
        return {
            "embedding": features.mean(0).cpu().tolist(),
            "shape": list(features.shape),
            "sampled_timestamps": row["_timestamps"],
            "pooling": "mean of final-layer video tokens",
        }

    def predict(self, request):
        row = self.prepare_request(request)
        self.model.eval()
        with torch.inference_mode():
            probabilities = self.logits([row]).float().softmax(-1)[0].cpu()
        index = int(probabilities.argmax())
        return {
            "label": self.settings.classes[index],
            "probabilities": dict(zip(self.settings.classes, probabilities.tolist())),
            "sampled_timestamps": row["_timestamps"],
        }

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        backbones.save_encoder(
            self.model.encoder,
            self.encoder_config,
            self.processing,
            path / "encoder",
            self.settings.backend,
        )
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.model.head.state_dict().items()},
            path / "head.safetensors",
        )
        write_json(
            path / "advai_metadata.json",
            {
                "schema_version": 1,
                "kind": "jepa",
                "model": asdict(self.settings),
                "training": asdict(self.training_settings),
                "source": self.source,
                "inventory": self.inventory(),
                "objective": "supervised single-label clip classification; not JEPA pretraining",
            },
        )
        return path

    @classmethod
    def load(cls, path, device="cpu", *, trainable=False, **options):
        path = resolve_export(path, **options)
        meta = json.loads((path / "advai_metadata.json").read_text())
        if meta.get("kind") != "jepa" or meta.get("schema_version") != 1:
            raise ValueError("Not a supported JEPA supervised inference export")
        obj = cls.__new__(cls)
        obj.settings, obj.training_settings = (
            ModelConfig(**meta["model"]),
            TrainingConfig(**meta["training"]),
        )
        obj.device, obj.source = torch.device(device), meta["source"]
        encoder, obj.encoder_config, obj.processing = backbones.load_encoder(
            path / "encoder", obj.settings.backend
        )
        obj._check_processing()
        obj.model = Classifier(encoder, obj.settings, obj.training_settings, obj.processing)
        obj.model.head.load_state_dict(load_file(path / "head.safetensors"), strict=True)
        obj.model.to(obj.device)
        obj.model.eval()
        # Policies are preserved for resumed training; inference is always no-grad.
        return obj
