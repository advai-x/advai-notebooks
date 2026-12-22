"""Validate unlabeled clips, pretrain, continue, diagnose and export V-JEPA 2."""

import argparse

from advai_notebooks.common.artifacts import write_json
from advai_notebooks.common.cli import print_result
from advai_notebooks.common.runtime import setup

from .config import load_config
from .data import load_data
from .evaluate import evaluate
from .model import PretrainModel
from .pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="advai-jepa-pretrain")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--root")
        if name == "run":
            command.add_argument("--resume")
        if name == "evaluate":
            command.add_argument("--checkpoint", required=True, help="Complete SSL bundle")
            command.add_argument("--split", choices=("validation", "test"), default="test")
            command.add_argument("--output", required=True)
    command = sub.add_parser("export")
    command.add_argument("--checkpoint", required=True, help="Complete SSL bundle")
    command.add_argument("--output", required=True)
    command.add_argument("--encoder", choices=("teacher", "student"), default="teacher")
    args = parser.parse_args(argv)
    if args.command == "export":
        model = PretrainModel.load(args.checkpoint)
        result = {"encoder_export": str(model.export_encoder(args.output, args.encoder))}
    else:
        cfg = load_config(args.config, args.root)
        if args.command == "run":
            result = run(cfg, args.resume)
        else:
            rows, summary = load_data(cfg)
            device = setup(cfg)
            model = (
                PretrainModel.load(args.checkpoint, device, cfg.model.max_weight_memory_gb)
                if args.command == "evaluate"
                else PretrainModel(cfg.model, device, cfg.root)
            )
            if (model.settings.num_frames, model.settings.crop_size) != (
                cfg.model.num_frames,
                cfg.model.crop_size,
            ):
                raise ValueError("Evaluation clip semantics differ from the SSL bundle")
            if args.command == "validate":
                result = {
                    "task": "jepa_pretrain",
                    "data": summary,
                    "inventory": model.inventory(),
                    "grid": model.grid,
                }
            else:
                result = evaluate(model, rows[args.split], cfg, args.split)
                write_json(args.output, result)
    print_result(result)
