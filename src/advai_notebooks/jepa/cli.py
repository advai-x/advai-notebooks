"""Validate, train, evaluate, extract, classify and export local video encoders."""

from advai_notebooks.common.artifacts import write_json
from advai_notebooks.common.cli import (
    experiment_parser,
    hub_arguments,
    hub_options,
    inference_arguments,
    print_result,
    publish_parser,
    publish_result,
    read_inputs,
)
from advai_notebooks.common.runtime import resolve_device, setup

from .config import load_config
from .data import load_data, prepare_data
from .evaluate import evaluate
from .model import JEPAModel
from .pipeline import run
from .publish import publish


def main(argv=None):
    parser, sub = experiment_parser("advai-jepa")
    publish_parser(sub)
    for name in ("predict", "extract"):
        inference_arguments(sub.add_parser(name))
    export = sub.add_parser("export")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    hub_arguments(export)
    args = parser.parse_args(argv)
    if args.command == "publish":
        publish_result(args, publish)
        return
    if args.command in {"predict", "extract", "export"}:
        model = JEPAModel.load(args.checkpoint, resolve_device(args.device), **hub_options(args))
        if args.command == "export":
            from pathlib import Path

            destination = Path(args.output)
            if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
                raise ValueError("Export destination must be new or empty")
            result = {"export": str(model.save(destination))}
        else:
            operation = model.predict if args.command == "predict" else model.extract
            result = [operation(row) for row in read_inputs(args.input)]
            write_json(args.output, result)
    else:
        cfg = load_config(args.config, args.root)
        if args.command == "run":
            result = run(cfg, args.resume)
        else:
            rows, summary = load_data(cfg)
            device = setup(cfg)
            if args.command == "validate":
                model = JEPAModel(cfg.model, device, cfg.root, cfg.training)
                prepared = prepare_data(rows, model, cfg)
                result = {
                    "kind": "jepa",
                    "data": summary,
                    "parameter_inventory": model.inventory(),
                    "prepared_rows": {key: len(values) for key, values in prepared.items()},
                }
            else:
                model = JEPAModel.load(args.checkpoint, device, **hub_options(args))
                result = evaluate(model, prepare_data(rows, model, cfg), cfg, args.split)
                write_json(args.output, result)
    print_result(result)
