"""Single-label local clips, source-level split guards and optional frozen caches."""

from collections import Counter

from advai_notebooks.common.artifacts import digest
from advai_notebooks.common.media import records, split_rows

from .media import inspect_clip


def load_data(cfg):
    path = cfg.path(cfg.data.samples)
    rows, summary = records(path)
    clips, selected, frames, intervals = {}, {}, {}, {}
    hashes = []
    for row in rows:
        if row.get("label") not in cfg.model.classes:
            raise ValueError("Unknown label; use an exact configured class name")
        metadata = inspect_clip(row, path.parent, cfg.model.num_frames, cfg.data)
        for field, seen in (("_clip_hash", clips), ("_sample_hash", selected)):
            previous = seen.setdefault(metadata[field], row["split"])
            if previous != row["split"]:
                raise ValueError("Identical decoded clip crosses splits")
        for source in metadata.get("_source_frames", []):
            previous = frames.setdefault(source, row["split"])
            if previous != row["split"]:
                raise ValueError("Source frame crosses splits")
        if "_video" in metadata:
            values = intervals.setdefault(metadata["_video"], [])
            for start, end, split in values:
                if split != row["split"] and max(start, metadata["_start"]) < min(
                    end, metadata["_end"]
                ):
                    raise ValueError("Overlapping source-video intervals cross splits")
            values.append((metadata["_start"], metadata["_end"], row["split"]))
        row.update(metadata)
        hashes.append(metadata["_clip_hash"])
    train_labels = {r["label"] for r in rows if r["split"] == "train"}
    if train_labels != set(cfg.model.classes):
        raise ValueError("Every configured class must occur in the training split")
    summary.update(
        media_fingerprint=digest(hashes),
        class_counts={
            split: dict(Counter(r["label"] for r in values))
            for split, values in split_rows(rows).items()
        },
        temporal_sampling="Deterministic uniform frame indices; no repetition or padding.",
    )
    return rows, summary


def prepare_data(rows, model, cfg, *, fit=False):
    del fit
    if model.settings.classes != cfg.model.classes:
        raise ValueError("Configured classes/order differ from the inference export")
    if any(
        getattr(model.settings, name) != getattr(cfg.model, name)
        for name in ("backend", "num_frames", "crop_size")
    ):
        raise ValueError("Clip/backend semantics differ from the inference export")
    prepared = split_rows(
        [{**row, "_target": cfg.model.classes.index(row["label"])} for row in rows]
    )
    if cfg.data.cache_features:
        if model.training_settings.mode != "probe":
            raise ValueError("Cannot cache a trainable encoder")
        model.cache_features(prepared, cfg.path(cfg.data.cache_dir))
    return prepared
