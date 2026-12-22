"""Actual lossless PyAV clips, bounds, temporal provenance and leakage checks."""

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from advai_notebooks.jepa.config import DataConfig, load_config
from advai_notebooks.jepa.data import load_data
from advai_notebooks.jepa.media import inspect_clip, read_clip

ROOT = Path(__file__).resolve().parents[2]


def video(path, count=8):
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width, stream.height, stream.pix_fmt = 16, 16, "bgr0"
        for index in range(count):
            pixels = np.zeros((16, 16, 3), dtype=np.uint8)
            pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2] = index * 20, 30, 80
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_real_video_decode_sampling_and_bounds(tmp_path):
    video(tmp_path / "clip.mkv")
    row = {"video": "clip.mkv", "start_seconds": 0.1, "end_seconds": 0.7}
    metadata = inspect_clip(row, tmp_path, 4, DataConfig())
    assert metadata["_timestamps"] == pytest.approx([0.1, 0.3, 0.4, 0.6])
    frames = read_clip(metadata)
    assert len(frames) == 4
    assert [np.asarray(frame)[0, 0, 0] for frame in frames] == [20, 60, 80, 120]
    for limits, error in [
        (DataConfig(max_decode_frames=4), "max_decode_frames"),
        (DataConfig(max_frame_pixels=32), "max_frame_pixels"),
        (DataConfig(max_clip_seconds=0.2), "max_clip_seconds"),
    ]:
        with pytest.raises(ValueError, match=error):
            inspect_clip(row, tmp_path, 4, limits)
    with pytest.raises(ValueError, match="too few frames"):
        inspect_clip({**row, "end_seconds": 0.3}, tmp_path, 4, DataConfig())


def test_source_video_overlap_cannot_cross_splits(tmp_path):
    import shutil

    shutil.copytree(ROOT / "data/sample/jepa", tmp_path / "data")
    video(tmp_path / "data/clip.mkv")
    cfg = load_config(ROOT / "configs/jepa/smoke.yaml")
    cfg.data.samples = str(tmp_path / "data/clips.jsonl")
    rows = [json.loads(line) for line in Path(cfg.data.samples).read_text().splitlines()]
    for index, start, end in [(0, 0.0, 0.4), (-1, 0.2, 0.6)]:
        rows[index].pop("frames")
        rows[index].pop("timestamps")
        rows[index].update(video="clip.mkv", start_seconds=start, end_seconds=end)
    Path(cfg.data.samples).write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="Overlapping source-video"):
        load_data(cfg)


@pytest.mark.parametrize("path", ["../outside.ppm", "/tmp/frame.ppm", "missing.ppm"])
def test_frame_path_guards(tmp_path, path):
    with pytest.raises(ValueError):
        inspect_clip(
            {"frames": [path] * 4, "timestamps": [0, 0.1, 0.2, 0.3]}, tmp_path, 4, DataConfig()
        )
