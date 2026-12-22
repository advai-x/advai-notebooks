"""Explicit inference-only publication; neither clips nor feature caches are uploaded."""

from advai_notebooks.common.native_publication import publish as upload

from .model import JEPAModel


def publish(export_dir, repo_id, **options):
    return upload(
        export_dir,
        repo_id,
        "jepa",
        JEPAModel,
        "Supervised V-JEPA 2 / 2.1 clip classifier: frozen linear/attentive probe, last-block or full encoder adaptation. "
        "This is not self-supervised JEPA pretraining, video generation or a robot planner. "
        "Tiny smoke encoders and fixtures are random/synthetic and do not establish real quality. "
        "Reload with `advai_notebooks.jepa.model.JEPAModel.load(repo_id)`. "
        "Upstream checkpoint and dataset licenses remain applicable; repository MIT licensing does not replace them.",
        asset_names=("head.safetensors", "processing.json", "UPSTREAM.json"),
        pipeline_tag="video-classification",
        **options,
    )
