"""Deterministic RGB motion fixtures; refuse to overwrite different local content."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(root=ROOT):
    destination = root / "data/sample/jepa"
    files, rows = {}, []
    for index in range(12):
        tag = f"clip-{index:02d}"
        direction = "right" if index % 2 else "left"
        frames = []
        for time in range(4):
            name = f"frames/{tag}-{time}.ppm"
            frames.append(name)
            lines = ["P3", "16 16", "255"]
            for y in range(16):
                values = []
                for x in range(16):
                    moving = 2 + time * 2 if direction == "right" else 10 - time * 2
                    square = moving <= x < moving + 3 and 5 <= y < 9
                    values.extend(
                        [220, 110 + index * 3, 40] if square else [12 + index * 5, 16 + y, 18 + x]
                    )
                lines.append(" ".join(str(x) for x in values))
            files[name] = "\n".join(lines) + "\n"
        rows.append(
            {
                "id": tag,
                "group_id": tag,
                "split": "train" if index < 8 else "validation" if index < 10 else "test",
                "frames": frames,
                "timestamps": [0, 0.1, 0.2, 0.3],
                "label": direction,
            }
        )
    files["clips.jsonl"] = "\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n"
    files["pretrain.jsonl"] = (
        "\n".join(
            json.dumps({k: v for k, v in row.items() if k != "label"}, separators=(",", ":"))
            for row in rows
        )
        + "\n"
    )
    for name, content in files.items():
        path = destination / name
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Refusing to overwrite differing fixture: {path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    print(
        f"Verified {len(rows)} synthetic clips, labeled/unlabeled records and {len(files) - 2} frames; not natural video."
    )


if __name__ == "__main__":
    prepare()
