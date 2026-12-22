"""Actual SSL gradients, hidden-pixel independence, EMA, recovery and downstream handoff."""

import copy
import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from transformers import VJEPA2Model

from advai_notebooks.common.runtime import setup
from advai_notebooks.jepa.config import load_config as probe_config
from advai_notebooks.jepa.model import JEPAModel
from advai_notebooks.jepa.pipeline import run as probe_run
from advai_notebooks.jepa.pretrain.config import load_config, validate_config
from advai_notebooks.jepa.pretrain.data import load_data
from advai_notebooks.jepa.pretrain.evaluate import evaluate
from advai_notebooks.jepa.pretrain.inputs import inputs
from advai_notebooks.jepa.pretrain.masking import sample_masks
from advai_notebooks.jepa.pretrain.model import PretrainModel, weight_budget
from advai_notebooks.jepa.pretrain.pipeline import learning_rate, momentum, optimizer_step, run

ROOT = Path(__file__).resolve().parents[2]


def config(path):
    cfg = load_config(ROOT / "configs/jepa/pretrain/smoke.yaml")
    cfg.output_dir = str(path)
    return cfg


def weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def test_masks_are_bounded_nonempty_disjoint_and_reproducible(tmp_path):
    cfg = config(tmp_path)
    for grid in ((2, 2, 2), (4, 7, 7)):
        a = sample_masks(3, grid, cfg.masking, torch.Generator().manual_seed(4))
        b = sample_masks(3, grid, cfg.masking, torch.Generator().manual_seed(4))
        assert all(torch.equal(x, y) for x, y in zip(a, b))
        for context, target in zip(*a):
            assert len(context) and len(target)
            assert not set(context.tolist()) & set(target.tolist())
            assert len(context.unique()) == len(context)
            assert len(target.unique()) == len(target)
            assert min(context.min(), target.min()) >= 0
            assert max(context.max(), target.max()) < torch.tensor(grid).prod()
    cfg.masking.spatial_scale = [1.0, 1.0]
    cfg.masking.temporal_scale = [1.0, 1.0]
    cfg.masking.aspect_ratio = [1.0, 1.0]
    with pytest.raises(ValueError, match="no visible"):
        sample_masks(1, (2, 2, 2), cfg.masking)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_hidden_pixels_cannot_influence_student_and_true_gradients(tmp_path, checkpointing):
    cfg = config(tmp_path)
    model = PretrainModel(cfg.model, setup(cfg), cfg.root, checkpointing)
    model.train(False)
    context = torch.tensor([[0, 2, 4, 6]])
    target = torch.tensor([[1, 3, 5, 7]])
    pixels = torch.randn(1, 4, 3, 16, 16)
    changed = pixels.clone()
    changed[:, :, :, :, 8:] += torch.randn_like(changed[:, :, :, :, 8:]) * 5
    a = model.predict_targets(pixels, context, target)
    b = model.predict_targets(changed, context, target)
    assert torch.equal(a, b), "Hidden pixels must be removed before the first student attention"
    assert not torch.equal(
        model.teacher(pixels).last_hidden_state, model.teacher(changed).last_hidden_state
    )
    model.train()
    value, predicted, expected, _ = model.objective(pixels, context, target)
    assert not expected.requires_grad
    assert torch.allclose(value, (predicted - expected).abs().mean())
    value.backward()
    assert any(
        p.grad is not None and p.grad.abs().sum() for p in model.student.encoder.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum() for p in model.student.predictor.parameters()
    )
    assert all(p.grad is None and not p.requires_grad for p in model.teacher.parameters())
    before = weights(model.teacher)
    optimizer = torch.optim.AdamW(
        [p for p in model.student.parameters() if p.requires_grad], lr=0.001
    )
    _, ema = optimizer_step(model, optimizer, cfg.training, 0, 4)
    for name, teacher in model.teacher.named_parameters():
        expected = before[name] * ema + model.student.encoder.state_dict()[name] * (1 - ema)
        torch.testing.assert_close(teacher, expected)
    a, b = weights(model.student), weights(model.teacher)
    next(p for p in model.student.parameters() if p.requires_grad).grad.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="non-finite"):
        optimizer_step(model, optimizer, cfg.training, 1, 4)
    assert all(torch.equal(v, model.student.state_dict()[k]) for k, v in a.items())
    assert all(torch.equal(v, model.teacher.state_dict()[k]) for k, v in b.items())


def test_evaluation_is_fixed_and_does_not_consume_training_rng(tmp_path):
    cfg = config(tmp_path)
    model = PretrainModel(cfg.model, setup(cfg), cfg.root)
    rows, summary = load_data(cfg)
    assert not summary["labels_used"] and all("label" not in r for r in rows["train"])
    before = torch.get_rng_state().clone()
    a = evaluate(model, rows["validation"], cfg)
    assert torch.equal(before, torch.get_rng_state())
    assert evaluate(model, rows["validation"], cfg) == a
    assert a["n_clips"] == 2 and a["n_target_tokens"] > 0
    assert a["teacher_feature_std"] > 0 and a["teacher_pooled_std"] > 0


@pytest.mark.parametrize("checkpointing", [False, True])
def test_exact_resume_all_networks_optimizer_schedules_rng_and_media(tmp_path, checkpointing):
    cfg = config(tmp_path / "whole")
    cfg.model.drop_path_rate = 0.1
    cfg.training.gradient_checkpointing = checkpointing
    whole = run(cfg)
    cfg.output_dir = str(tmp_path / "interrupted")

    def interrupt(epoch, state):
        if epoch == 1:
            raise InterruptedError("epoch boundary")

    with pytest.raises(InterruptedError):
        run(cfg, callbacks=(interrupt,))
    resumed = run(cfg, cfg.path(cfg.output_dir) / "latest")
    assert whole["history"] == resumed["history"]
    assert whole["test"] == resumed["test"]
    assert whole["global_step"] == resumed["global_step"] == 4
    a, b = (
        PretrainModel.load(whole["pretrain_export"]),
        PretrainModel.load(resumed["pretrain_export"]),
    )
    for first, second in ((a.student, b.student), (a.teacher, b.teacher)):
        assert all(torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items())
    assert run(cfg, cfg.path(cfg.output_dir) / "latest")["history"] == whole["history"]
    cfg.training.ema_start = 0.8
    with pytest.raises(ValueError, match="mismatch"):
        run(cfg, cfg.path(cfg.output_dir) / "latest")


def test_native_export_probe_finetune_and_domain_bundle_handoffs(tmp_path):
    cfg = config(tmp_path / "ssl")
    report = run(cfg)
    source = PretrainModel.load(report["pretrain_export"])
    native = VJEPA2Model.from_pretrained(report["encoder_export"], local_files_only=True)
    for name, value in source.teacher.state_dict().items():
        assert torch.equal(value, native.encoder.state_dict()[name])
    for name, value in source.student.predictor.state_dict().items():
        assert torch.equal(value, native.predictor.state_dict()[name])
    # Continuation preserves all three networks, rather than conflating EMA inference export with resume.
    domain = copy.deepcopy(cfg)
    domain.model.initialization, domain.model.id = "pretrained", report["pretrain_export"]
    initialized = PretrainModel(domain.model, "cpu", ROOT)
    for a, b in ((source.student, initialized.student), (source.teacher, initialized.teacher)):
        assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    domain.output_dir = str(tmp_path / "domain")
    domain.training.learning_rate /= 10
    result = run(domain)
    assert result["global_step"] == 4
    # Native inference exports can also initialize a fresh domain SSL experiment.
    domain.model.id = report["encoder_export"]
    fresh = PretrainModel(domain.model, "cpu", ROOT)
    assert all(
        torch.equal(v, fresh.student.encoder.state_dict()[k])
        for k, v in source.teacher.state_dict().items()
    )
    # Real supervised training uses the exported EMA encoder, with no random replacement.
    probe = probe_config(ROOT / "configs/jepa/smoke.yaml")
    probe.model.id = report["encoder_export"]
    probe.data.cache_dir = str(tmp_path / "features")
    probe.output_dir = str(tmp_path / "probe")
    initialized = JEPAModel(probe.model, "cpu", ROOT, probe.training)
    assert all(
        torch.equal(v, initialized.model.encoder.encoder.state_dict()[k])
        for k, v in source.teacher.state_dict().items()
    )
    probe_result = probe_run(probe)
    probe.model.id = probe_result["export"]
    probe.training.mode = "last_blocks"
    probe.data.cache_features = False
    probe.output_dir = str(tmp_path / "finetune")
    assert probe_run(probe)["training"]["epoch"] == 2


def test_incomplete_predictor_pin_and_budget_fail_instead_of_random_fallback(tmp_path):
    cfg = config(tmp_path)
    model = PretrainModel(cfg.model, setup(cfg), ROOT)
    native = model.export_encoder(tmp_path / "native")
    data = load_file(native / "model.safetensors")
    data.pop(next(k for k in data if k.startswith("predictor.")))
    save_file(data, native / "model.safetensors")
    cfg.model.initialization, cfg.model.id = "pretrained", str(native)
    with pytest.raises(ValueError, match="complete native"):
        PretrainModel(cfg.model, "cpu", ROOT)
    cfg.model.id = "facebook/vjepa2-vitl-fpc64-256"
    with pytest.raises(ValueError, match="revision"):
        PretrainModel(cfg.model, "cpu", ROOT)
    with pytest.raises(ValueError, match="weights exceed"):
        weight_budget(model.student.config, 1e-8)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("model", "initialization", "vjepa2_1"),
        ("model", "num_frames", 3),
        ("model", "id", "some-pretrained-model"),
        ("model", "revision", "main"),
        ("model", "hidden_size", 7),
        ("model", "crop_size", 17),
        ("training", "ema_start", 1.1),
        ("training", "ema_end", 0.1),
        ("training", "warmup_steps", -1),
        ("runtime", "precision", "fp16"),
        ("data", "candidate_frames", 2),
        ("augmentation", "crop_scale", [1, 0.5]),
        ("masking", "spatial_scale", [0, 1]),
    ],
)
def test_invalid_configuration(tmp_path, section, field, value):
    cfg = config(tmp_path)
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_unlabeled_contract_and_cross_split_media(tmp_path):
    cfg = config(tmp_path)
    raw = [json.loads(line) for line in (ROOT / cfg.data.samples).read_text().splitlines()]
    # Absolute media roots only in the test fixture: keep JSONL beside copied media via symlink.
    (tmp_path / "frames").symlink_to(ROOT / "data/sample/jepa/frames", target_is_directory=True)
    # An escaping symlink is intentionally invalid. For content guards use a real fixture copy.
    import shutil

    (tmp_path / "frames").unlink()
    shutil.copytree(ROOT / "data/sample/jepa/frames", tmp_path / "frames")
    cfg.data.samples = str(tmp_path / "records.jsonl")
    for mutation, pattern in (
        (lambda rows: rows[0].update(label="left"), "without labels"),
        (
            lambda rows: rows[-1].update(
                frames=rows[0]["frames"], timestamps=rows[0]["timestamps"]
            ),
            "cross splits",
        ),
    ):
        rows = copy.deepcopy(raw)
        mutation(rows)
        Path(cfg.data.samples).write_text("\n".join(json.dumps(r) for r in rows))
        with pytest.raises(ValueError, match=pattern):
            load_data(cfg)


def test_lr_ema_schedule_endpoints_and_cli(tmp_path, capsys):
    from advai_notebooks.jepa.pretrain.cli import main

    cfg = config(tmp_path / "run")
    assert learning_rate(0, 4, cfg.training) == cfg.training.learning_rate
    assert learning_rate(3, 4, cfg.training) == pytest.approx(cfg.training.learning_rate * 0.1)
    assert momentum(0, 4, cfg.training) == 0.9
    assert momentum(3, 4, cfg.training) == 0.99
    raw = cfg.to_dict()
    raw.pop("root")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    for command in ("validate", "run"):
        main([command, "--config", str(path), "--root", str(ROOT)])
        result = json.loads(capsys.readouterr().out)
    native = tmp_path / "export"
    main(["export", "--checkpoint", result["pretrain_export"], "--output", str(native)])
    capsys.readouterr()
    assert (native / "model.safetensors").is_file()
    main(
        [
            "evaluate",
            "--config",
            str(path),
            "--root",
            str(ROOT),
            "--checkpoint",
            result["pretrain_export"],
            "--output",
            str(tmp_path / "test.json"),
        ]
    )
    assert json.loads((tmp_path / "test.json").read_text())["n_clips"] == 2


def test_temporal_windows_and_one_spatial_transform_per_clip(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    import advai_notebooks.jepa.pretrain.inputs as media

    cfg = config(tmp_path)
    cfg.augmentation.crop_scale = [1.0, 1.0]
    cfg.augmentation.aspect_ratio = [1.0, 1.0]
    cfg.augmentation.horizontal_flip = 0
    frames = [Image.fromarray(np.full((16, 16, 3), i * 20, dtype=np.uint8)) for i in range(8)]
    monkeypatch.setattr(media, "read_clip", lambda row: frames)
    policy = {"crop_size": 16, "resize_shortest": 18}
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)

    def ids(value):
        return (((value * std + mean) * 255)[0, :, 0, 0, 0] / 20).round().int().tolist()

    assert ids(media.inputs([{}], cfg, policy, "cpu")) == [2, 3, 4, 5]
    starts = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        sampled = ids(media.inputs([{}], cfg, policy, "cpu", training=True))
        assert sampled == list(range(sampled[0], sampled[0] + 4))
        starts.append(sampled[0])
    assert len(set(starts)) == 2
    # Identical frames must receive identical crops/flips, rather than per-frame randomness.
    image = Image.fromarray(np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3))
    monkeypatch.setattr(media, "read_clip", lambda row: [image] * 8)
    cfg.augmentation.crop_scale = [0.4, 0.8]
    cfg.augmentation.horizontal_flip = 0.5
    actual = media.inputs([{}], cfg, policy, "cpu", training=True)
    assert all(torch.equal(frame, actual[0, 0]) for frame in actual[0])


def test_accumulation_equals_all_target_elements_with_unequal_microbatches(tmp_path, monkeypatch):
    import advai_notebooks.jepa.pretrain.pipeline as pipeline

    cfg = config(tmp_path)
    model = PretrainModel(cfg.model, setup(cfg), ROOT)
    reference = copy.deepcopy(model)
    pixels = torch.randn(3, 4, 3, 16, 16)
    rows = [{"index": i} for i in range(3)]
    groups = [rows[:2], rows[2:]]
    masks = [
        (torch.tensor([[0, 2, 4, 6]] * 2), torch.tensor([[1, 3]] * 2)),
        (torch.tensor([[0, 2, 4]]), torch.tensor([[1, 3, 5]])),
    ]
    values, targets = [], []
    reference.train()
    for group, (context, target) in zip(groups, masks):
        _, predicted, expected, _ = reference.objective(
            pixels[[r["index"] for r in group]], context, target
        )
        values.append(predicted.flatten())
        targets.append(expected.flatten())
    all_elements = (torch.cat(values) - torch.cat(targets)).abs().mean()
    all_elements.backward()
    ref_optimizer = torch.optim.SGD(reference.student.parameters(), lr=cfg.training.learning_rate)
    torch.nn.utils.clip_grad_norm_(reference.student.parameters(), cfg.training.max_grad_norm)
    ref_optimizer.step()
    monkeypatch.setattr(pipeline, "batches", lambda *args, **kwargs: groups)
    mask_iterator = iter(masks)
    monkeypatch.setattr(pipeline, "sample_masks", lambda *args: next(mask_iterator))
    monkeypatch.setattr(
        pipeline, "inputs", lambda group, *args, **kwargs: pixels[[r["index"] for r in group]]
    )
    optimizer = torch.optim.SGD(model.student.parameters(), lr=cfg.training.learning_rate)
    state = {"global_step": 0}
    actual = pipeline.train_epoch(model, rows, cfg, optimizer, state, 4)
    assert actual["n_target_tokens"] == 7 and state["global_step"] == 1
    assert actual["latent_l1"] == pytest.approx(float(all_elements.detach()))
    for name, value in model.student.state_dict().items():
        torch.testing.assert_close(
            value, reference.student.state_dict()[name], atol=1e-7, rtol=1e-5
        )


def test_epoch_zero_recovery_and_atomic_inference_export(tmp_path, monkeypatch):
    import advai_notebooks.jepa.pretrain.pipeline as pipeline

    cfg = config(tmp_path / "whole")
    complete = run(cfg)
    cfg.output_dir = str(tmp_path / "interrupted")
    original = pipeline.train_epoch

    def stop(*args, **kwargs):
        torch.rand(20)  # Simulate random work in a partially completed first epoch.
        raise InterruptedError("inside first epoch")

    monkeypatch.setattr(pipeline, "train_epoch", stop)
    with pytest.raises(InterruptedError):
        run(cfg)
    monkeypatch.setattr(pipeline, "train_epoch", original)
    original_export = PretrainModel.export_encoder

    def partial(self, path, which="teacher"):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "partial").write_text("interrupted")
        raise InterruptedError("during inference export")

    monkeypatch.setattr(PretrainModel, "export_encoder", partial)
    with pytest.raises(InterruptedError):
        run(cfg, cfg.path(cfg.output_dir) / "latest")
    assert not (cfg.path(cfg.output_dir) / "exports/epoch-2").exists()
    monkeypatch.setattr(PretrainModel, "export_encoder", original_export)
    recovered = run(cfg, cfg.path(cfg.output_dir) / "latest")
    assert complete["history"] == recovered["history"]
    assert complete["test"] == recovered["test"]
    assert (Path(recovered["encoder_export"]) / "model.safetensors").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual CUDA device required")
def test_native_cuda_bf16_backward_and_ema(tmp_path):
    from advai_notebooks.common.runtime import amp_context

    if not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support bf16")
    cfg = config(tmp_path)
    cfg.runtime.device, cfg.runtime.precision = "cuda", "bf16"
    model = PretrainModel(cfg.model, setup(cfg), ROOT, True)
    rows, _ = load_data(cfg)
    pixels = inputs(rows["train"][:2], cfg, model.processing, model.device, True)
    context, target = sample_masks(2, model.grid, cfg.masking)
    model.train()
    with amp_context(model.device, "bf16"):
        value, _, _, _ = model.objective(pixels, context, target)
    value.backward()
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=0.001)
    optimizer_step(model, optimizer, cfg.training, 0, 4)
    assert torch.isfinite(value)
    assert all(p.dtype == torch.float32 and p.grad is None for p in model.teacher.parameters())
