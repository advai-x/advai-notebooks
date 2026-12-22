"""Bounded local RGB clips with deterministic uniform-index temporal sampling."""

import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image


def local_path(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Media path must be nonempty relative text")
    value = Path(value)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("Media paths must be relative and cannot escape the dataset")
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Missing or escaping media file")
    return path


def image(path, max_pixels):
    with Image.open(path) as source:
        if source.width * source.height > max_pixels:
            raise ValueError("Frame exceeds max_frame_pixels")
        result = source.convert("RGB")
        result.load()
    return result


def frame_hash(frame):
    return hashlib.sha256(str(frame.size).encode() + frame.tobytes()).hexdigest()


def timestamps(values, count, max_seconds):
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
            for x in values
        )
        or any(b <= a for a, b in zip(values, values[1:]))
    ):
        raise ValueError("Timestamps must align with frames and increase strictly")
    if values[-1] - values[0] > max_seconds:
        raise ValueError("Clip exceeds max_clip_seconds")
    return values


def video_frames(path, start, end, *, max_frames, max_pixels):
    """Stream one bounded interval; never materialize all decoded video frames."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Input has no video stream")
        stream = container.streams.video[0]
        if stream.width * stream.height > max_pixels:
            raise ValueError("Frame exceeds max_frame_pixels")
        if start:
            container.seek(int(start / stream.time_base), stream=stream, backward=True)
        previous, seen = None, 0
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError("Video frames require presentation timestamps")
            time = float(frame.pts * frame.time_base)
            if time < start:
                continue
            if time >= end:
                break
            if not math.isfinite(time) or (previous is not None and time <= previous):
                raise ValueError("Video presentation timestamps must increase strictly")
            previous, seen = time, seen + 1
            if seen > max_frames:
                raise ValueError("Clip exceeds max_decode_frames")
            if frame.width * frame.height > max_pixels:
                raise ValueError("Frame exceeds max_frame_pixels")
            yield time, frame.to_image().convert("RGB")


def inspect_clip(row, root, num_frames, limits):
    has_frames, has_video = "frames" in row, "video" in row
    if has_frames == has_video:
        raise ValueError("Each clip requires either frames or video, not both")
    hashes, paths, times, shape = [], [], [], None
    if has_frames:
        values = row["frames"]
        if (
            not isinstance(values, list)
            or not num_frames <= len(values) <= limits.max_decode_frames
        ):
            raise ValueError("Frame count must satisfy num_frames and max_decode_frames")
        times = timestamps(row.get("timestamps"), len(values), limits.max_clip_seconds)
        paths = [local_path(root, value) for value in values]
        if len(set(paths)) != len(paths):
            raise ValueError("A clip cannot repeat the same frame file")
        iterator = (
            (time, image(path, limits.max_frame_pixels)) for time, path in zip(times, paths)
        )
    else:
        path = local_path(root, row["video"])
        start, end = row.get("start_seconds"), row.get("end_seconds")
        if (
            any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                for x in (start, end)
            )
            or not 0 <= start < end
        ):
            raise ValueError("Video requires finite 0 <= start_seconds < end_seconds")
        if end - start > limits.max_clip_seconds:
            raise ValueError("Clip exceeds max_clip_seconds")
        iterator = video_frames(
            path,
            start,
            end,
            max_frames=limits.max_decode_frames,
            max_pixels=limits.max_frame_pixels,
        )
        times = []
    for time, frame in iterator:
        if shape is None:
            shape = frame.size
        if frame.size != shape:
            raise ValueError("All frames in a clip must have the same size")
        hashes.append(frame_hash(frame))
        if has_video:
            times.append(time)
    if len(hashes) < num_frames:
        raise ValueError("Clip has too few frames; repeating/padding temporal content is disabled")
    selected = np.linspace(0, len(hashes) - 1, num_frames).round().astype(int).tolist()
    result = {
        "_indices": selected,
        "_timestamps": [times[i] for i in selected],
        "_clip_hash": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        "_sample_hash": hashlib.sha256("".join(hashes[i] for i in selected).encode()).hexdigest(),
        "_limits": {"max_frames": limits.max_decode_frames, "max_pixels": limits.max_frame_pixels},
    }
    if has_frames:
        result["_frames"] = [str(paths[i]) for i in selected]
        result["_source_frames"] = [str(p) for p in paths]
    else:
        result.update(_video=str(path), _start=float(start), _end=float(end))
    return result


def read_clip(row):
    if "_frames" in row:
        result = [image(path, row["_limits"]["max_pixels"]) for path in row["_frames"]]
    else:
        selected, result = set(row["_indices"]), []
        for i, (time, frame) in enumerate(
            video_frames(row["_video"], row["_start"], row["_end"], **row["_limits"])
        ):
            if i in selected:
                result.append(frame)
            if i >= row["_indices"][-1]:
                break
        if len(result) != len(selected):
            raise ValueError("Video changed since validation")
    actual = hashlib.sha256("".join(frame_hash(frame) for frame in result).encode()).hexdigest()
    if actual != row["_sample_hash"]:
        raise ValueError("Clip pixels changed since validation")
    return result
