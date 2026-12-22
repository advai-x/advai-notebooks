"""Unlabeled local clips, with source/media separation across all three splits."""

from advai_notebooks.common.artifacts import digest
from advai_notebooks.common.media import records, split_rows
from advai_notebooks.jepa.media import inspect_clip


def load_data(cfg):
    path = cfg.path(cfg.data.samples)
    rows, summary = records(path)
    content, frames, intervals = {}, {}, {}
    hashes = []
    for row in rows:
        allowed = {
            "id",
            "group_id",
            "split",
            "frames",
            "timestamps",
            "video",
            "start_seconds",
            "end_seconds",
        }
        if set(row) - allowed:
            raise ValueError("SSL records must contain only clip/provenance fields, without labels")
        meta = inspect_clip(row, path.parent, cfg.data.candidate_frames, cfg.data)
        for key in ("_clip_hash", "_sample_hash"):
            previous = content.setdefault((key, meta[key]), row["split"])
            if previous != row["split"]:
                raise ValueError("Identical decoded clips cross splits")
        for frame in meta.get("_source_frames", []):
            if frames.setdefault(frame, row["split"]) != row["split"]:
                raise ValueError("Source frames cross splits")
        if "_video" in meta:
            previous = intervals.setdefault(meta["_video"], [])
            for start, end, split in previous:
                if split != row["split"] and max(start, meta["_start"]) < min(end, meta["_end"]):
                    raise ValueError("Overlapping video intervals cross splits")
            previous.append((meta["_start"], meta["_end"], row["split"]))
        row.update(meta)
        hashes.append(meta["_clip_hash"])
    summary["media_fingerprint"] = digest(hashes)
    summary["labels_used"] = False
    return split_rows(rows), summary
