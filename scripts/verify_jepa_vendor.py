"""Compare private encoder sources against their pinned upstream revision (read-only)."""

import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src/advai_notebooks/jepa/_vendor"


def rewritten(text):
    replacements = {
        "from src.masks.utils import apply_masks": "from .masks import apply_masks",
        "from src.utils.tensors import trunc_normal_": "from .tensors import trunc_normal_",
        "from app.vjepa_2_1.models.utils.modules import Block": "from .modules import Block",
        "from app.vjepa_2_1.models.utils.patch_embed import PatchEmbed, PatchEmbed3D": "from .patch_embed import PatchEmbed, PatchEmbed3D",
        "from timm.models.layers import drop_path": "from timm.layers import drop_path",
    }
    for before, after in replacements.items():
        text = text.replace(before, after)
    return text


def verify():
    manifest = json.loads((VENDOR / "UPSTREAM.json").read_text())
    for original, local in manifest["files"].items():
        url = f"https://raw.githubusercontent.com/facebookresearch/vjepa2/{manifest['revision']}/{original}"
        with urlopen(url, timeout=30) as response:
            upstream = response.read().decode("utf-8")
        if (VENDOR / local).read_text().rstrip() != rewritten(upstream).rstrip():
            raise ValueError(f"Vendored file differs beyond documented import rewrites: {local}")
    print(f"Verified {len(manifest['files'])} files against upstream {manifest['revision']}.")


if __name__ == "__main__":
    verify()
