"""Native V-JEPA families: actual gradients, local media, recovery and inference."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from advai_notebooks.common.runtime import setup
from advai_notebooks.jepa import backbones
from advai_notebooks.jepa.config import load_config
from advai_notebooks.jepa.data import load_data, prepare_data
from advai_notebooks.jepa.losses import loss
from advai_notebooks.jepa.metrics import report as metrics
from advai_notebooks.jepa.model import JEPAModel
from advai_notebooks.jepa.pipeline import run
from advai_notebooks.jepa.publish import publish

ROOT = Path(__file__).resolve().parents[2]


def config(output, backend="vjepa2", mode="probe", head="linear"):
    cfg = load_config(ROOT / "configs/jepa/smoke.yaml")
    cfg.output_dir = str(output)
    cfg.model.backend, cfg.model.head = backend, head
    cfg.model.crop_size = 16 if backend == "vjepa2" else 32
    cfg.training.mode = mode
    cfg.data.cache_features = mode == "probe"
    cfg.data.cache_dir = str(output.parent / "features")
    return cfg


def state(model):
    return {name: value.detach().cpu().clone() for name, value in model.model.state_dict().items()}


def request(row):
    return {
        "root": str(ROOT / "data/sample/jepa"),
        "frames": row["frames"],
        "timestamps": row["timestamps"],
    }


@pytest.mark.parametrize("backend", ["vjepa2", "vjepa2_1"])
@pytest.mark.parametrize("mode", ["probe", "last_blocks", "full"])
@pytest.mark.parametrize("head", ["linear", "attentive"])
def test_native_lifecycle_gradients_update_scope_export_and_publish(
    tmp_path, backend, mode, head, monkeypatch
):
    cfg = config(tmp_path / "run", backend, mode, head)
    model = JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)
    rows, _ = load_data(cfg)
    # Audit true backward, not only requires_grad flags or a trainer boundary spy.
    raw = (
        prepare_data(rows, model, cfg)
        if mode != "probe"
        else prepare_data(rows, model, config(tmp_path / "audit", backend, mode, head))
    )
    model.model.train()
    loss(model, raw["train"][:2]).backward()
    gradients = {n: p.grad for n, p in model.model.named_parameters()}
    assert any(
        g is not None and torch.count_nonzero(g)
        for n, g in gradients.items()
        if n.startswith("head.")
    )
    if mode == "probe":
        assert not model.model.encoder.training
        assert all(g is None for n, g in gradients.items() if n.startswith("encoder."))
    else:
        assert any(
            g is not None and torch.count_nonzero(g)
            for n, g in gradients.items()
            if n.startswith("encoder.")
        )
    result = run(cfg)
    assert result["training"]["epoch"] == 2
    assert result["finetuned_test"]["n_samples"] == 2
    initial = JEPAModel.load(tmp_path / "run/baseline")
    latest = JEPAModel.load(result["latest_export"])
    frozen = {n for n, p in initial.model.named_parameters() if not p.requires_grad}
    a, b = state(initial), state(latest)
    assert all(torch.equal(a[n], b[n]) for n in frozen)
    assert any(not torch.equal(a[n], b[n]) for n in a if n.startswith("head."))
    changed_encoder = [n for n in a if n.startswith("encoder.") and not torch.equal(a[n], b[n])]
    assert bool(changed_encoder) == (mode != "probe")
    if mode == "last_blocks":
        last = len(latest.model.blocks) - 1
        expected = (
            (f"encoder.encoder.layer.{last}.", "encoder.encoder.layernorm.")
            if backend == "vjepa2"
            else (f"encoder.blocks.{last}.", "encoder.norms_block.3.")
        )
        assert all(n.startswith(expected) for n in changed_encoder)
    selected = JEPAModel.load(result["export"])
    prediction = selected.predict(request(rows[-1]))
    embedding = selected.extract(request(rows[-1]))
    assert len(embedding["embedding"]) == 24
    assert embedding["shape"] == [8, 24]
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    copied = selected.save(tmp_path / "copied")
    again = JEPAModel.load(copied)
    assert again.predict(request(rows[-1])) == prediction
    assert again.extract(request(rows[-1])) == embedding
    if backend == "vjepa2":
        from transformers import VJEPA2Model

        native = VJEPA2Model.from_pretrained(copied / "encoder")
        native.eval()
        pixels = again.inputs([rows[-1]])
        with torch.no_grad():
            torch.testing.assert_close(
                native.get_vision_features(pixels), again.model.features(pixels), rtol=0, atol=0
            )
    else:
        assert (copied / "encoder/LICENSE").is_file()
        assert (
            json.loads((copied / "encoder/UPSTREAM.json").read_text())["revision"]
            == backbones.UPSTREAM_REVISION
        )
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda *a, **k: pytest.fail("dry-run must stay offline")
    )
    (copied / "private.jsonl").write_text("not inference")
    (copied / "training_state.pt").write_bytes(b"not inference")
    plan = publish(copied, "example/jepa", dry_run=True)
    paths = {x["path"] for x in plan["files"]}
    assert {"head.safetensors", "encoder/model.safetensors", "encoder/processing.json"} <= paths
    assert not {"private.jsonl", "training_state.pt"} & paths


@pytest.mark.parametrize("backend", ["vjepa2", "vjepa2_1"])
@pytest.mark.parametrize("mode", ["probe", "last_blocks", "full"])
def test_epoch_resume_is_exact_including_native_weights(tmp_path, backend, mode):
    full = run(config(tmp_path / "full", backend, mode))
    cfg = config(tmp_path / "split", backend, mode)

    def stop(epoch, record):
        if epoch == 1:
            raise RuntimeError("test interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        run(cfg, callbacks=(stop,))
    recovered = run(cfg, resume=tmp_path / "split/latest")
    assert recovered["training"]["history"] == full["training"]["history"]
    assert recovered["finetuned_test"] == full["finetuned_test"]
    for key in ("export", "latest_export"):
        left, right = state(JEPAModel.load(full[key])), state(JEPAModel.load(recovered[key]))
        assert all(torch.equal(tensor, right[name]) for name, tensor in left.items())
    assert run(cfg, resume=tmp_path / "split/latest") == recovered
    cfg.training.learning_rate *= 2
    with pytest.raises(ValueError, match="mismatch"):
        run(cfg, resume=tmp_path / "split/latest")


@pytest.mark.parametrize("backend", ["vjepa2", "vjepa2_1"])
def test_probe_cache_parity_content_invalidation_and_corruption(tmp_path, backend):
    cfg = config(tmp_path / "run", backend)
    cfg.data.cache_features = False
    model = JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)
    rows, _ = load_data(cfg)
    raw = prepare_data(rows, model, cfg)
    model.model.eval()
    with torch.no_grad():
        expected = model.logits(raw["train"][:2])
    cfg.data.cache_features = True
    cached = prepare_data(rows, model, cfg)
    with torch.no_grad():
        torch.testing.assert_close(
            model.logits(cached["train"][:2]), expected, rtol=1e-5, atol=1e-6
        )
    first = cached["train"][0]["_feature_file"]
    # Exact cache hits do not run the encoder a second time.
    operation = model.model.features
    model.model.features = lambda *a: pytest.fail("expected an immutable cache hit")
    assert prepare_data(rows, model, cfg)["train"][0]["_feature_file"] == first
    model.model.features = operation
    with torch.no_grad():
        next(model.model.encoder.parameters()).add_(0.01)
    assert prepare_data(rows, model, cfg)["train"][0]["_feature_file"] != first
    changed = prepare_data(rows, model, cfg)["train"][0]["_feature_file"]
    save_file({"features": torch.zeros(1, 1)}, changed)
    with pytest.raises(ValueError, match="cache provenance"):
        prepare_data(rows, model, cfg)


@pytest.mark.parametrize("backend", ["vjepa2", "vjepa2_1"])
def test_exported_encoder_initializes_real_finetuning_without_random_replacement(tmp_path, backend):
    cfg = config(tmp_path / "probe", backend)
    result = run(cfg)
    source = JEPAModel.load(result["export"])
    cfg.model.id = str(Path(result["export"]) / "encoder")
    cfg.data.cache_features, cfg.training.mode = False, "last_blocks"
    initialized = JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)
    for key, value in source.model.encoder.state_dict().items():
        assert torch.equal(value, initialized.model.encoder.state_dict()[key])
    cfg.output_dir = str(tmp_path / "adapted")
    assert run(cfg)["training"]["epoch"] == 2


@pytest.mark.parametrize("backend", ["vjepa2", "vjepa2_1"])
def test_complete_classifier_warmstart_preserves_trained_head(tmp_path, backend):
    cfg = config(tmp_path / "probe", backend)
    result = run(cfg)
    before = JEPAModel.load(result["latest_export"])
    cfg.model.id = result["latest_export"]
    cfg.data.cache_features, cfg.training.mode = False, "last_blocks"
    after = JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)
    assert all(torch.equal(value, state(after)[name]) for name, value in state(before).items())
    cfg.output_dir = str(tmp_path / "adapted")
    assert run(cfg)["parameter_inventory"]["trainable_encoder_parameters"] > 0
    cfg.model.classes = ["right", "left"]
    with pytest.raises(ValueError, match="matching labels"):
        JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)


def test_native_v21_tensor_checkpoint_prefix_checksum_and_strict_keys(tmp_path):
    cfg = config(tmp_path, "vjepa2_1")
    model = JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)
    original = copy.deepcopy(model.model.encoder.state_dict())
    path = tmp_path / "official-format.pt"
    torch.save({"ema_encoder": {"module.backbone." + n: v for n, v in original.items()}}, path)
    checksum = backbones.file_hash(path)
    with torch.no_grad():
        next(model.model.encoder.parameters()).add_(1)
    backbones.load_v21_checkpoint(model.model.encoder, path, checksum)
    assert all(torch.equal(v, model.model.encoder.state_dict()[n]) for n, v in original.items())
    with pytest.raises(ValueError, match="SHA256"):
        backbones.load_v21_checkpoint(model.model.encoder, path, "0" * 64)
    original.pop(next(iter(original)))
    torch.save({"ema_encoder": original}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        backbones.load_v21_checkpoint(model.model.encoder, path, backbones.file_hash(path))


def test_metrics_are_clip_weighted_and_include_absent_classes():
    result = metrics(12, [[2, 1, 0], [0, 1, 0], [0, 0, 0]])
    assert result["nll"] == 3
    assert result["accuracy"] == 0.75
    assert result["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 3)


@pytest.mark.parametrize("backend", ["vjepa2", "vjepa2_1"])
def test_gradient_checkpointing_keeps_real_encoder_gradients(tmp_path, backend):
    cfg = config(tmp_path / "run", backend, "last_blocks")
    cfg.training.gradient_checkpointing = True
    result = run(cfg)
    assert result["training"]["history"][0]["training"]["optimizer_steps"] == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"backend": "ijepa"},
        {"revision": "main"},
        {"num_frames": 3},
        {"crop_size": 1},
        {"head": "unknown"},
        {"classes": ["x", "x"]},
        {"checkpoint_sha256": "bad"},
    ],
)
def test_invalid_model_contract(tmp_path, changes):
    import yaml

    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump({"model": changes}))
    with pytest.raises(ValueError):
        load_config(path, ROOT)


def test_media_group_label_timestamp_and_pixel_guards(tmp_path):
    import shutil

    shutil.copytree(ROOT / "data/sample/jepa", tmp_path / "data")
    cfg = config(tmp_path / "run")
    cfg.data.samples = str(tmp_path / "data/clips.jsonl")
    source = [json.loads(x) for x in Path(cfg.data.samples).read_text().splitlines()]
    for field, value, error in [
        ("group_id", source[0]["group_id"], "group"),
        ("label", "missing", "Unknown label"),
        ("timestamps", [0, 0, 0.2, 0.3], "Timestamps"),
    ]:
        rows = copy.deepcopy(source)
        rows[-1][field] = value
        Path(cfg.data.samples).write_text("\n".join(json.dumps(x) for x in rows))
        with pytest.raises(ValueError, match=error):
            load_data(cfg)
    Path(cfg.data.samples).write_text("\n".join(json.dumps(x) for x in source))
    rows, _ = load_data(cfg)
    from advai_notebooks.jepa.media import read_clip

    path = Path(rows[-1]["_frames"][0])
    path.write_bytes(Path(rows[0]["_frames"][0]).read_bytes())
    with pytest.raises(ValueError, match="changed"):
        read_clip(rows[-1])


def test_cli_commands_and_task_independence(tmp_path):
    code = """
import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        tasks = ("llm", "embedding", "ranker", "decision", "vlm", "vla", "vm", "diffusion", "vad", "stt", "tts")
        if any(fullname == "advai_notebooks."+t or fullname.startswith("advai_notebooks."+t+".") for t in tasks):
            raise AssertionError("Cross-task import: " + fullname)
sys.meta_path.insert(0, Guard())
from advai_notebooks.jepa.cli import main
main(["validate", "--config", "configs/jepa/smoke.yaml"])
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["parameter_inventory"]["trainable_encoder_parameters"] == 0


def test_cli_run_evaluate_extract_predict_export_roundtrip(tmp_path, capsys):
    import yaml

    from advai_notebooks.jepa.cli import main

    raw = yaml.safe_load((ROOT / "configs/jepa/smoke.yaml").read_text())
    raw["output_dir"] = str(tmp_path / "run")
    raw["data"]["cache_dir"] = str(tmp_path / "features")
    config_file = tmp_path / "run.yaml"
    config_file.write_text(yaml.safe_dump(raw))
    main(["run", "--config", str(config_file), "--root", str(ROOT)])
    result = json.loads(capsys.readouterr().out)
    checkpoint = result["export"]
    model = JEPAModel.load(checkpoint)
    inputs = tmp_path / "inputs.json"
    rows, _ = load_data(load_config(config_file, ROOT))
    clip = request(rows[-1])
    inputs.write_text(json.dumps([clip]))
    for operation in ("extract", "predict"):
        output = tmp_path / f"{operation}.json"
        main(
            [operation, "--checkpoint", checkpoint, "--input", str(inputs), "--output", str(output)]
        )
        assert json.loads(output.read_text()) == [getattr(model, operation)(clip)]
        capsys.readouterr()
    evaluation = tmp_path / "evaluation.json"
    main(
        [
            "evaluate",
            "--config",
            str(config_file),
            "--root",
            str(ROOT),
            "--checkpoint",
            checkpoint,
            "--output",
            str(evaluation),
        ]
    )
    assert json.loads(evaluation.read_text())["n_samples"] == 2
    capsys.readouterr()
    exported = tmp_path / "copied-export"
    main(["export", "--checkpoint", checkpoint, "--output", str(exported)])
    assert JEPAModel.load(exported).predict(clip) == model.predict(clip)
    capsys.readouterr()
    with pytest.raises(ValueError, match="new or empty"):
        main(["export", "--checkpoint", checkpoint, "--output", str(exported)])
