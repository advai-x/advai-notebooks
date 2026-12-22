"""Independent supervised JEPA lifecycle with the neutral native epoch executor."""

import json
from pathlib import Path

from advai_notebooks.common.artifacts import write_json
from advai_notebooks.common.native_training import run as execute
from advai_notebooks.common.task_configuration import validate_native

from .config import validate_config
from .data import load_data, prepare_data
from .evaluate import evaluate
from .losses import loss
from .model import JEPAModel


def run(cfg, resume=None, *, callbacks=()):
    validate_native(cfg)
    validate_config(cfg)
    result = execute(
        cfg, JEPAModel, load_data, prepare_data, loss, evaluate, resume=resume, callbacks=callbacks
    )
    meta = json.loads((Path(result["export"]) / "advai_metadata.json").read_text())
    result["parameter_inventory"] = meta["inventory"]
    result["objective"] = (
        "supervised single-label clip classification; not JEPA self-supervised training"
    )
    result["feature_cache"] = {
        "enabled": cfg.data.cache_features,
        "note": "Frozen encoder features only; invalidated by weights, clip pixels, preprocessing and code.",
    }
    write_json(cfg.path(cfg.output_dir) / "report.json", result)
    return result
