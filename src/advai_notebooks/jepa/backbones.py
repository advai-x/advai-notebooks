"""Pinned native video encoders, without Hub code execution or SSL training."""

import hashlib
import json
from functools import partial
from pathlib import Path

import torch
import torch.utils.checkpoint
from safetensors.torch import load_file, save_file

from advai_notebooks.common.artifacts import write_json

UPSTREAM_REVISION = "204698b45b3712590f06245fbfba32d3be539812"


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def budget(model, limit):
    size = sum(p.numel() * 4 for p in model.parameters())
    if size / 1e9 > limit:
        raise ValueError(
            "Weight-only fp32 lower bound exceeds max_weight_memory_gb; "
            "activations, gradients and optimizer need additional memory"
        )


def v21_encoder(config):
    from ._vendor.vision_transformer import VisionTransformer

    expected = {
        "img_size",
        "num_frames",
        "patch_size",
        "tubelet_size",
        "embed_dim",
        "depth",
        "num_heads",
    }
    if set(config) != expected or config["depth"] not in {12, 24}:
        raise ValueError("Unsupported native V-JEPA 2.1 encoder configuration")
    return VisionTransformer(
        **config,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        use_sdpa=True,
        use_rope=True,
        use_silu=False,
        wide_silu=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        n_output_distillation=1,
    )


def load_v21_checkpoint(encoder, path, expected_sha256):
    """Only tensor-only, content-verified EMA weights; never permissive key loading."""
    if file_hash(path) != expected_sha256:
        raise ValueError("V-JEPA 2.1 checkpoint SHA256 mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint.get("ema_encoder")
    if not isinstance(state, dict):
        raise ValueError("Official distilled ViT-B checkpoint must contain ema_encoder")
    cleaned = {}
    for name, value in state.items():
        for prefix in ("module.", "backbone."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        if name in cleaned:
            raise ValueError("Duplicate native encoder key")
        cleaned[name] = value
    encoder.load_state_dict(cleaned, strict=True)


def initialize(settings, root):
    from transformers import AutoConfig, VJEPA2Config, VJEPA2Model

    path = Path(settings.id).expanduser()
    if not path.is_absolute():
        path = Path(root or ".") / path
    if path.is_dir() and (path / "advai_metadata.json").is_file():
        raise ValueError("Use the export's encoder/ directory to initialize a new task head")
    if settings.backend == "vjepa2":
        if settings.id == "tiny":
            config = VJEPA2Config(
                hidden_size=24,
                num_hidden_layers=2,
                num_attention_heads=2,
                crop_size=settings.crop_size,
                patch_size=8,
                frames_per_clip=settings.num_frames,
                tubelet_size=2,
                mlp_ratio=2,
                pred_hidden_size=24,
                pred_num_attention_heads=2,
                pred_num_hidden_layers=1,
                pred_num_mask_tokens=2,
            )
            encoder = VJEPA2Model(config)
            source = {"id": "tiny", "backend": "vjepa2", "random": True}
            processing = {
                "crop_size": settings.crop_size,
                "resize_shortest": settings.crop_size + 2,
            }
        else:
            identifier = str(path) if path.is_dir() else settings.id
            if not path.is_dir() and settings.revision is None:
                raise ValueError("Pin an immutable revision SHA for the V-JEPA 2 Hub model")
            config = AutoConfig.from_pretrained(
                identifier, revision=settings.revision, trust_remote_code=False
            )
            if config.model_type != "vjepa2":
                raise ValueError("backend vjepa2 requires a native V-JEPA 2 model")
            if config.crop_size != settings.crop_size:
                raise ValueError("crop_size differs from the pinned encoder configuration")
            with torch.device("meta"):
                empty = VJEPA2Model(config)
            budget(empty, settings.max_weight_memory_gb)
            del empty
            encoder = VJEPA2Model.from_pretrained(
                identifier,
                config=config,
                revision=settings.revision,
                trust_remote_code=False,
                dtype=torch.float32,
            )
            if path.is_dir() and (path / "processing.json").is_file():
                processing = json.loads((path / "processing.json").read_text())
            else:
                from huggingface_hub import hf_hub_download

                processor = (
                    path / "video_preprocessor_config.json"
                    if path.is_dir()
                    else Path(
                        hf_hub_download(
                            identifier, "video_preprocessor_config.json", revision=settings.revision
                        )
                    )
                )
                raw = json.loads(processor.read_text())
                if (
                    raw.get("image_mean") != [0.485, 0.456, 0.406]
                    or raw.get("image_std") != [0.229, 0.224, 0.225]
                    or raw.get("resample") != 2
                    or not raw.get("do_center_crop")
                ):
                    raise ValueError("Unsupported checkpoint preprocessing policy")
                processing = {
                    "crop_size": settings.crop_size,
                    "resize_shortest": raw["size"]["shortest_edge"],
                }
            source = {
                "id": identifier,
                "revision": settings.revision,
                "backend": "vjepa2",
                "random": False,
            }
        # The native full package retains the unused predictor for interoperability.
        # Only get_vision_features participates in supervised training.
        encoder.predictor.requires_grad_(False)
        return encoder, encoder.config.to_dict(), processing, source

    if settings.id == "tiny":
        config = dict(
            img_size=settings.crop_size,
            num_frames=settings.num_frames,
            patch_size=16,
            tubelet_size=2,
            embed_dim=24,
            depth=12,
            num_heads=2,
        )
        encoder = v21_encoder(config)
        source = {
            "id": "tiny",
            "backend": "vjepa2_1",
            "random": True,
            "code_revision": UPSTREAM_REVISION,
        }
        processing = {"crop_size": settings.crop_size, "resize_shortest": settings.crop_size + 2}
    elif path.is_dir():
        config = json.loads((path / "config.json").read_text())
        if config.pop("model_type", None) != "advai-vjepa2_1":
            raise ValueError("Expected a native exported V-JEPA 2.1 encoder directory")
        with torch.device("meta"):
            empty = v21_encoder(config)
        budget(empty, settings.max_weight_memory_gb)
        del empty
        encoder = v21_encoder(config)
        encoder.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        processing = json.loads((path / "processing.json").read_text())
        source = {
            "id": str(path),
            "backend": "vjepa2_1",
            "code_revision": UPSTREAM_REVISION,
            "checkpoint_sha256": file_hash(path / "model.safetensors"),
            "random": False,
        }
    else:
        if not path.is_file() or settings.checkpoint_sha256 is None:
            raise ValueError(
                "V-JEPA 2.1 requires a local official ViT-B checkpoint and checkpoint_sha256; "
                "download explicitly, never execute the floating Hub loader"
            )
        if settings.crop_size != 384:
            raise ValueError("The real 2.1 ViT-B preset requires crop_size 384")
        config = dict(
            img_size=384,
            num_frames=64,
            patch_size=16,
            tubelet_size=2,
            embed_dim=768,
            depth=12,
            num_heads=12,
        )
        with torch.device("meta"):
            empty = v21_encoder(config)
        budget(empty, settings.max_weight_memory_gb)
        del empty
        encoder = v21_encoder(config)
        load_v21_checkpoint(encoder, path, settings.checkpoint_sha256)
        source = {
            "id": str(path),
            "backend": "vjepa2_1",
            "code_revision": UPSTREAM_REVISION,
            "checkpoint_sha256": settings.checkpoint_sha256,
            "random": False,
        }
        processing = {"crop_size": 384, "resize_shortest": 438}
    if config["img_size"] != settings.crop_size:
        raise ValueError("crop_size differs from the exported native encoder")
    return encoder, config, processing, source


def save_encoder(encoder, config, processing, path, backend):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if backend == "vjepa2":
        encoder.save_pretrained(path, safe_serialization=True)
    else:
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in encoder.state_dict().items()},
            path / "model.safetensors",
        )
        write_json(path / "config.json", {"model_type": "advai-vjepa2_1", **config})
        from shutil import copyfile

        for name in ("LICENSE", "UPSTREAM.json"):
            copyfile(Path(__file__).parent / "_vendor" / name, path / name)
    write_json(path / "processing.json", processing)


def load_encoder(path, backend):
    if backend == "vjepa2":
        from transformers import VJEPA2Model

        encoder = VJEPA2Model.from_pretrained(path, local_files_only=True, dtype=torch.float32)
        config = encoder.config.to_dict()
    else:
        config = json.loads((Path(path) / "config.json").read_text())
        if config.pop("model_type", None) != "advai-vjepa2_1":
            raise ValueError("Not a native V-JEPA 2.1 encoder")
        encoder = v21_encoder(config)
        encoder.load_state_dict(load_file(Path(path) / "model.safetensors"), strict=True)
    return encoder, config, json.loads((Path(path) / "processing.json").read_text())
