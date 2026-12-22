"""SSL-specific optimizer/EMA ordering, schedules and atomic epoch recovery."""

import json
import math
import os
import tempfile
from pathlib import Path

import torch

from advai_notebooks.common.artifacts import digest, write_json
from advai_notebooks.common.checkpoint import capture_rng, restore_rng
from advai_notebooks.common.native_training import batches, environment
from advai_notebooks.common.provenance import source_fingerprint
from advai_notebooks.common.runtime import amp_context, setup

from .config import validate_config
from .data import load_data
from .evaluate import evaluate
from .inputs import inputs
from .masking import sample_masks
from .model import PretrainModel


def learning_rate(step, total, settings):
    if step < settings.warmup_steps:
        return settings.learning_rate * (step + 1) / settings.warmup_steps
    progress = (step - settings.warmup_steps) / max(1, total - settings.warmup_steps - 1)
    return settings.learning_rate * (
        settings.min_lr_ratio + (1 - settings.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    )


def momentum(step, total, settings):
    return settings.ema_start + (settings.ema_end - settings.ema_start) * step / max(total - 1, 1)


def optimizer_step(model, optimizer, settings, step, total):
    parameters = [p for p in model.student.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(parameters, settings.max_grad_norm, error_if_nonfinite=True)
    lr, ema = learning_rate(step, total, settings), momentum(step, total, settings)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()  # No teacher or scheduler update if loss/gradients/optimizer fail.
    model.update_teacher(ema)
    return lr, ema


def train_epoch(model, rows, cfg, optimizer, state, total_steps):
    model.train()
    groups = batches(rows, cfg.training.batch_size, shuffle=True)
    total, tokens = 0.0, 0
    for start in range(0, len(groups), cfg.training.gradient_accumulation):
        window = groups[start : start + cfg.training.gradient_accumulation]
        masks = [sample_masks(len(group), model.grid, cfg.masking) for group in window]
        weights = [len(group) * target.shape[1] for group, (_, target) in zip(window, masks)]
        denominator = sum(weights)
        optimizer.zero_grad(set_to_none=True)
        for group, (context, target), weight in zip(window, masks, weights):
            pixels = inputs(group, cfg, model.processing, model.device, training=True)
            with amp_context(model.device, cfg.runtime.precision):
                value, _, _, _ = model.objective(pixels, context, target)
            if not torch.isfinite(value):
                raise ValueError("Nonfinite SSL training loss; optimizer and EMA not advanced")
            (value * weight / denominator).backward()
            total += float(value.detach()) * weight
            tokens += weight
        lr, ema = optimizer_step(model, optimizer, cfg.training, state["global_step"], total_steps)
        state["global_step"] += 1
    return {
        "latent_l1": total / tokens,
        "n_target_tokens": tokens,
        "optimizer_steps": math.ceil(len(groups) / cfg.training.gradient_accumulation),
        "last_learning_rate": lr,
        "last_ema_momentum": ema,
    }


def save_checkpoint(output, model, optimizer, state):
    parent = output / "checkpoints"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"checkpoint-{state['epoch']}"
    if destination.exists():
        raise ValueError("Checkpoint exists; use a clean output or the latest pointer")
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=parent) as temporary:
        staging = Path(temporary) / "complete"
        model.save(staging / "model")
        torch.save(
            {"optimizer": optimizer.state_dict(), "rng": capture_rng(model.device)},
            staging / "training_state.pt",
        )
        write_json(staging / "state.json", state)
        staging.rename(destination)
    write_json(output / "latest/state.json", {"checkpoint": str(destination.relative_to(output))})
    write_json(output / "history.json", state["history"])


def run(cfg, resume=None, *, callbacks=()):
    validate_config(cfg)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("SSL currently supports single-process training")
    device = setup(cfg)
    prepared, summary = load_data(cfg)
    output = cfg.path(cfg.output_dir)
    total_steps = cfg.training.epochs * math.ceil(
        math.ceil(len(prepared["train"]) / cfg.training.batch_size)
        / cfg.training.gradient_accumulation
    )
    if cfg.training.warmup_steps >= total_steps:
        raise ValueError("warmup_steps must be smaller than the full optimizer-step budget")
    checkpoint_path = None
    if resume:
        if cfg.path(str(resume)) != output / "latest":
            raise ValueError("Resume requires this experiment's output_dir/latest")
        pointer = json.loads((output / "latest/state.json").read_text())
        checkpoint_path = (output / pointer["checkpoint"]).resolve()
        if not checkpoint_path.is_relative_to((output / "checkpoints").resolve()):
            raise ValueError("Invalid checkpoint pointer")
        state = json.loads((checkpoint_path / "state.json").read_text())
        model = PretrainModel.load(
            checkpoint_path / "model", device, cfg.model.max_weight_memory_gb
        )
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output is not empty; choose a new directory or resume")
        model = PretrainModel(cfg.model, device, cfg.root, cfg.training.gradient_checkpointing)
        state = {"schema_version": 1, "epoch": 0, "global_step": 0, "history": []}
    model.gradient_checkpointing = cfg.training.gradient_checkpointing
    settings = cfg.to_dict()
    settings.pop("root")
    settings.pop("output_dir")
    signature = digest(
        {
            "config": settings,
            "data": summary,
            "environment": environment(),
            "device": str(device),
            "source": source_fingerprint("jepa/pretrain"),
            "initialization": model.source,
            "planned_optimizer_steps": total_steps,
        }
    )
    if resume and (state.get("signature") != signature or state.get("schema_version") != 1):
        raise ValueError("Resume configuration/data/environment/source mismatch")
    if not 0 <= state["epoch"] <= cfg.training.epochs or state["global_step"] != state["epoch"] * (
        total_steps // cfg.training.epochs
    ):
        raise ValueError("Invalid completed-epoch optimizer/scheduler position")
    parameters = [p for p in model.student.parameters() if p.requires_grad]
    cls = torch.optim.AdamW if cfg.training.optimizer == "adamw" else torch.optim.Adam
    optimizer = cls(
        parameters, lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay
    )
    if resume:
        tensors = torch.load(
            checkpoint_path / "training_state.pt", weights_only=True, map_location="cpu"
        )
        optimizer.load_state_dict(tensors["optimizer"])
        restore_rng(tensors["rng"], device)
    else:
        output.mkdir(parents=True, exist_ok=True)
        state["signature"] = signature
        write_json(output / "config.json", cfg.to_dict())
        write_json(output / "data_summary.json", summary)
        write_json(output / "environment.json", environment())
        model.save(output / "baseline")
        write_json(
            output / "baseline_validation.json", evaluate(model, prepared["validation"], cfg)
        )
        # Boundary zero also allows recovery after an interruption during the first epoch.
        save_checkpoint(output, model, optimizer, state)
    for epoch in range(state["epoch"] + 1, cfg.training.epochs + 1):
        training = train_epoch(model, prepared["train"], cfg, optimizer, state, total_steps)
        validation = evaluate(model, prepared["validation"], cfg)
        state["epoch"] = epoch
        state["history"].append({"epoch": epoch, "training": training, "validation": validation})
        save_checkpoint(output, model, optimizer, state)
        for callback in callbacks:
            callback(epoch, state)
    # Rebuild derivatives from the completed checkpoint; these files never provide resume state.
    model.save(output / "pretrain_export")
    native = output / "exports" / f"epoch-{state['epoch']}"
    if not native.exists():
        native.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".export-", dir=native.parent) as temporary:
            staging = Path(temporary) / "complete"
            model.export_encoder(staging, "teacher")
            staging.rename(native)
    result = {
        "task": "jepa_pretrain",
        "objective": "masked latent L1 prediction with EMA",
        "epoch": state["epoch"],
        "global_step": state["global_step"],
        "history": state["history"],
        "planned_optimizer_steps": total_steps,
        "parameter_inventory": model.inventory(),
        "pretrain_export": str(output / "pretrain_export"),
        "encoder_export": str(native),
        "test": evaluate(model, prepared["test"], cfg, "test"),
        "export_policy": "Final fixed-budget EMA encoder; no minimum moving-target-loss selection",
        "downstream_quality": "Not measured by SSL diagnostics; use an independent frozen probe.",
    }
    write_json(output / "report.json", result)
    return result
