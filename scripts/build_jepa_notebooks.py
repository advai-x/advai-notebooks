"""Scaffold paired JEPA probe/fine-tuning tutorials; replacement clears outputs."""

import argparse
import textwrap
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def make(tutorial, chinese):
    cells = []
    stem = "01_probe" if tutorial == "probe" else "02_finetune"
    title = "Frozen video probes" if tutorial == "probe" else "Supervised video-encoder fine-tuning"
    title_zh = "冻结视频编码器的 Probe" if tutorial == "probe" else "视频编码器监督微调"

    def prose(en, zh):
        cells.append(nbf.v4.new_markdown_cell(zh if chinese else en))

    def code(source):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip()))

    prose(
        f"# JEPA: {title}\n\nEnglish | [简体中文]({stem}.zh-CN.ipynb)\n\n## Goal\n\n"
        "Use the same CLI implementation to train and reload native V-JEPA 2 and V-JEPA 2.1 "
        "clip classifiers. Defaults use random, genuinely native small encoders and 12 synthetic "
        "four-frame clips. This verifies supervision and artifacts, not natural-video quality. "
        "This is **not JEPA self-supervised pretraining**, video generation or robot planning.",
        f"# JEPA：{title_zh}\n\n[English]({stem}.ipynb) | 简体中文\n\n## Goal / 目标\n\n"
        "调用与 CLI 相同的实现，训练和重载原生 V-JEPA 2 / V-JEPA 2.1 clip 分类器。默认使用真正的"
        "随机小型原生编码器和 12 个四帧合成片段，只验证监督与产物流程，不证明真实视频质量。"
        "这不是 JEPA 自监督预训练、视频生成或机器人规划。",
    )
    prose(
        "## Setup\n\nUse a kernel with `.[jepa,notebooks,publish]`; the next cell installs only "
        "in Colab. This track pins Transformers 5.18.0 and supports single-device fp32. "
        "Do not mix the incompatible TTS/STT extras into this runtime. No model weights are "
        "downloaded by default; no uploads occur. For real training keep clips, caches and "
        "checkpoints on persistent storage, with the applicable model/data licenses.",
        "## Setup / 环境\n\nKernel 需安装 `.[jepa,notebooks,publish]`；下一格仅在 Colab 安装。"
        "固定 Transformers 5.18.0，首版单设备 fp32；不混装不兼容的 STT/TTS extras。"
        "默认不下载模型权重，不上传产物。真实 clip、缓存、checkpoint 放在持久存储，并遵守模型/数据许可。",
    )
    code("""
        import importlib.util
        import subprocess
        import sys
        from pathlib import Path

        try:
            IN_COLAB = importlib.util.find_spec("google.colab") is not None
        except ModuleNotFoundError:
            IN_COLAB = False
        if IN_COLAB:
            ROOT = Path("/content/advai-notebooks")
            if not ROOT.exists():
                subprocess.run(["git", "clone", "--depth", "1",
                                "https://github.com/advai-x/advai-notebooks.git", str(ROOT)], check=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e",
                            f"{ROOT}[jepa,notebooks,publish]"], check=True)
        else:
            ROOT = next(path for path in [Path.cwd(), *Path.cwd().parents]
                        if (path / "pyproject.toml").is_file())
        print("Repository ready; default encoders are native random tiny models.")
    """)
    prose(
        "### Parameters\n\nEach execution gets fresh output directories. Both backends use the "
        "same labels and split policy; they do not share weights or imply a quality comparison. "
        "The 2.1 encoder comes from a pinned, locally packaged official implementation.",
        "### 参数\n\n每次执行创建新输出目录。两个后端使用相同 label 和划分规则，但不共享权重，"
        "也不构成质量对照。2.1 使用已固定版本、随包提供的官方编码器实现。",
    )
    code(f"""
        import copy
        import json
        import uuid
        import warnings
        import torch
        import matplotlib.pyplot as plt
        from IPython.display import Markdown, display
        from transformers.utils import logging as hf_logging
        from advai_notebooks.common.runtime import setup
        from advai_notebooks.jepa.config import load_config
        from advai_notebooks.jepa.data import load_data, prepare_data
        from advai_notebooks.jepa.media import read_clip
        from advai_notebooks.jepa.model import JEPAModel
        from advai_notebooks.jepa.pipeline import run
        from advai_notebooks.jepa.publish import publish

        hf_logging.disable_progress_bar()
        # Hide only the pinned upstream SDP context's known deprecation notice.
        warnings.filterwarnings("ignore", category=FutureWarning,
                                message=r".*torch.backends.cuda.sdp_kernel.*")
        plt.rcParams.update({{"font.family": "DejaVu Sans", "font.size": 11}})
        BACKENDS = ("vjepa2", "vjepa2_1")
        HEAD = "linear"  # Also supports "attentive"; token caches use more disk space.
        MODE = "{"probe" if tutorial == "probe" else "last_blocks"}"  # Fine-tuning also supports "full".
        run_id = uuid.uuid4().hex[:8]
        configurations, reports, inputs = {{}}, {{}}, {{}}
        for backend in BACKENDS:
            preset = "smoke.yaml" if backend == "vjepa2" else "smoke_vjepa21.yaml"
            cfg = load_config(ROOT / "configs/jepa" / preset, ROOT)
            cfg.model.head = HEAD
            cfg.output_dir = f"outputs/jepa/{stem}-{{backend}}-{{run_id}}"
            cfg.data.cache_dir = f"outputs/jepa/tutorial-cache-{{run_id}}"
            configurations[backend] = cfg
            inputs[backend], summary = load_data(cfg)
        print({{"backends": BACKENDS, "head": HEAD, "requested_mode": MODE,
               "split_counts": summary["splits"], "classes": cfg.model.classes}})
    """)
    prose(
        "## Steps\n\n### 1. Inspect temporal input\n\nThe example is a moving colored square, "
        "not natural action footage. Split original recordings before clipping. Each figure "
        "frame is an actual selected input with its presentation time; frames are neither "
        "repeated nor padded. Both backends resize/crop according to their saved policy.",
        "## Steps / 步骤\n\n### 1. 检查时序输入\n\n示例是移动色块，不是真实动作视频。先按原始录制"
        "划分再切 clip。图中是实际采样帧及时间戳，不重复或 padding；两个后端按各自保存的规则 resize/crop。",
    )
    code("""
        row = inputs[BACKENDS[0]][0]
        frames = read_clip(row)
        fig, axes = plt.subplots(1, len(frames), figsize=(7.2, 2.1), layout="constrained")
        for axis, frame, time in zip(axes, frames, row["_timestamps"]):
            axis.imshow(frame)
            axis.set_title(f"t = {time:.1f} s")
            axis.axis("off")
        fig.suptitle(f"Synthetic input · {row['id']} · label: {row['label']}")
        plt.show()
    """)
    if tutorial == "finetune":
        prose(
            "### 2. Start from a complete trained probe\n\nFirst create a small probe export. "
            "Then initialize a **new** experiment from that complete classifier, preserving "
            "both encoder and trained head. Use `encoder/` instead when intentionally changing "
            "classes or creating a new head. This is weight initialization, not optimizer resume.",
            "### 2. 从完整已训练 Probe 初始化\n\n先创建小型 probe 导出，再由完整分类器初始化新实验，"
            "保留 encoder 和已训练 head。仅在有意更换类别或新建 head 时使用 `encoder/`。"
            "这是权重初始化，不是恢复 optimizer。",
        )
        code("""
            assert MODE in {"last_blocks", "full"}
            for backend, cfg in configurations.items():
                probe_cfg = copy.deepcopy(cfg)
                probe_cfg.output_dir += "-probe"
                probe_cfg.training.epochs = 1
                probe = run(probe_cfg)
                cfg.model.id = probe["latest_export"]
                cfg.training.mode, cfg.training.gradient_checkpointing = MODE, True
                cfg.data.cache_features = False
                initialized = JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)
                previous = JEPAModel.load(probe["latest_export"])
                for name, value in previous.model.state_dict().items():
                    assert torch.equal(value, initialized.model.state_dict()[name])
                print(backend, initialized.inventory())
                del initialized, previous
        """)
    else:
        prose(
            "### 2. Check frozen and trainable parameters\n\nOnly the probe head updates. "
            "Frozen encoders stay in eval mode, preventing stochastic feature drift. Cached "
            "features are bound to encoder weights, clip pixels, preprocessing and software. "
            "Linear heads cache pooled vectors; attentive heads cache token sequences.",
            "### 2. 检查冻结与可训练参数\n\n仅更新 probe head，冻结 encoder 始终保持 eval，避免"
            "随机特征漂移。缓存绑定编码器权重、片段像素、预处理和软件版本；linear 缓存均值向量，"
            "attentive 缓存 token 序列。",
        )
        code("""
            for backend, cfg in configurations.items():
                model = JEPAModel(cfg.model, setup(cfg), cfg.root, cfg.training)
                prepared = prepare_data(inputs[backend], model, cfg)
                assert model.inventory()["trainable_encoder_parameters"] == 0
                assert model.inventory()["trainable_head_parameters"] > 0
                assert all("_feature_file" in item for values in prepared.values() for item in values)
                print(backend, model.inventory())
                del model, prepared
        """)
    prose(
        "### 3. Train, interrupt after a complete epoch, then recover\n\nThe saved "
        "checkpoint includes optimizer and RNG state. Configuration, input media and runtime "
        "must stay unchanged. `latest` is a completed-epoch checkpoint pointer, not an inference export.",
        "### 3. 训练、在完整 epoch 后中断并恢复\n\nCheckpoint 包含 optimizer/RNG。配置、媒体与"
        "运行环境保持不变；`latest` 是完整 epoch 指针，不是推理导出。",
    )
    code("""
        class TutorialInterruption(Exception):
            pass

        def stop_after_epoch_one(epoch, state):
            if epoch == 1:
                raise TutorialInterruption("Complete epoch-one checkpoint saved.")

        for backend, cfg in configurations.items():
            try:
                run(cfg, callbacks=(stop_after_epoch_one,))
            except TutorialInterruption as error:
                print(backend, str(error))
            reports[backend] = run(cfg, resume=cfg.path(cfg.output_dir) / "latest")
            assert reports[backend]["training"]["epoch"] == cfg.training.epochs
            print(backend, {"selected_epoch": reports[backend]["training"]["best_epoch"]})
    """)
    prose(
        "### 4. Inspect validation selection and held-out diagnostics\n\nNLL is supervised "
        "classification CE per clip, not a JEPA pretraining loss. Validation selects including "
        "epoch zero; test never selects weights. Two synthetic test clips cannot measure real "
        "quality or rank these architectures. Macro F1 includes every configured class.",
        "### 4. 检查验证选模与留出诊断\n\nNLL 是每 clip 监督分类 CE，不是 JEPA 预训练损失。"
        "Validation 包含 epoch zero 选模，test 不选权重。两个合成 test clip 不能衡量真实质量或比较"
        "两种架构；macro F1 包含所有配置类别。",
    )
    code("""
        colors = {"vjepa2": "#176EAA", "vjepa2_1": "#A64B12"}
        markers = {"vjepa2": "o", "vjepa2_1": "s"}
        fig, axis = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
        for backend, report in reports.items():
            baseline = json.loads((configurations[backend].path(configurations[backend].output_dir)
                                   / "baseline_validation.json").read_text())
            values = [baseline["metrics"]["nll"]] + [item["validation"]["metrics"]["nll"]
                     for item in report["training"]["history"]]
            axis.plot(range(len(values)), values, marker=markers[backend], color=colors[backend],
                      label=f"{backend} · random tiny origin")
        axis.set(xlabel="Completed epoch (0 = baseline)", ylabel="Validation NLL (nats / clip)",
                 title="Synthetic validation — not a quality benchmark", ylim=(0, None), xticks=[0, 1, 2])
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
        plt.show()

        table = "| Backend | Test clips | Baseline NLL | Selected NLL | Selected accuracy |\\n| --- | ---: | ---: | ---: | ---: |\\n"
        for backend, report in reports.items():
            before, after = report["baseline_test"], report["finetuned_test"]
            table += (f"| {backend} | {after['n_samples']} | {before['metrics']['nll']:.4f} | "
                      f"{after['metrics']['nll']:.4f} | {after['metrics']['accuracy']:.1%} |\\n")
        display(Markdown(table))
    """)
    prose(
        "## Checks\n\nInspect final-epoch weights separately from the validation-selected model: "
        "epoch zero can legitimately remain selected. Reload, extract a mean visual embedding "
        "and classify one clip, then preview an inference-only publication package offline.",
        "## Checks / 检查\n\n最终 epoch 与验证选中模型分别检查，epoch zero 可以合法胜出。"
        "重载、提取视觉均值向量、分类一个 clip，再离线预览仅含推理产物的发布包。",
    )
    code("""
        for backend, report in reports.items():
            output = configurations[backend].path(configurations[backend].output_dir)
            baseline, latest = JEPAModel.load(output / "baseline"), JEPAModel.load(report["latest_export"])
            initial, final = baseline.model.state_dict(), latest.model.state_dict()
            frozen = {name for name, value in baseline.model.named_parameters() if not value.requires_grad}
            assert all(torch.equal(initial[name], final[name]) for name in frozen)
            assert any(not torch.equal(value, final[name]) for name, value in initial.items()
                       if name.startswith("head."))
            encoder_changed = any(not torch.equal(value, final[name]) for name, value in initial.items()
                                  if name.startswith("encoder."))
            assert encoder_changed == (MODE != "probe")
            selected = JEPAModel.load(report["export"])
            source = inputs[backend][-1]
            clip = {"root": str(ROOT / "data/sample/jepa"),
                    "frames": source["frames"], "timestamps": source["timestamps"]}
            prediction, embedding = selected.predict(clip), selected.extract(clip)
            copied = selected.save(output / "copied-export")
            assert JEPAModel.load(copied).predict(clip) == prediction
            assert len(embedding["embedding"]) == 24
            plan = publish(copied, f"example/{backend}-smoke", dry_run=True)
            names = {item["path"] for item in plan["files"]}
            assert "head.safetensors" in names and "encoder/model.safetensors" in names
            assert not any("feature-cache" in name or name.endswith((".ppm", ".jsonl", ".pt")) for name in names)
            print(backend, {"synthetic_prediction": prediction["label"],
                            "embedding_shape": embedding["shape"], "publication": plan["status"]})
    """)
    prose(
        "## Next Steps\n\nRead the [full guide](../../docs/jepa.md). Copy a real V-JEPA 2 or "
        "2.1 preset to ignored `configs/local/`, replace labels/data/output paths and keep `--root .`. "
        "V-JEPA 2 pins the HF revision; 2.1 requires an explicitly downloaded local distilled "
        "ViT-B checkpoint and matching SHA256. No floating remote code is executed. The real "
        "16-frame recipes and our probe heads are not the paper's benchmark setup. Test "
        "target-hardware memory, gradients and held-out quality before long runs; free Colab fit "
        "and real pretrained GPU fine-tuning are not established by these CPU examples. "
        "Self-supervised pretraining and action-conditioned World Models are later scopes.",
        "## Next Steps / 下一步\n\n阅读[完整指南](../../docs/jepa.zh-CN.md)。复制真实 V-JEPA 2 / "
        "2.1 模板到被忽略的 `configs/local/`，替换类别、数据与输出路径，使用 `--root .`。"
        "2 固定 HF revision；2.1 需显式下载本地蒸馏 ViT-B 权重并填写 SHA256，不执行浮动远程代码。"
        "真实 16 帧配方和本项目 probe 不是论文 benchmark 设置；长训前验证目标硬件内存、梯度和留出质量。"
        "这些 CPU 样例不证明免费 Colab 适配或真实预训练 GPU 微调。自监督预训练和动作条件世界模型另行扩展。",
    )
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )
    nbf.validate(notebook)
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true", help="Explicitly clear saved outputs")
    args = parser.parse_args()
    paths = [
        (kind, chinese, ROOT / f"notebooks/jepa/{stem}{'.zh-CN' if chinese else ''}.ipynb")
        for kind, stem in (("probe", "01_probe"), ("finetune", "02_finetune"))
        for chinese in (False, True)
    ]
    if not args.replace and any(path.exists() for _, _, path in paths):
        raise ValueError("Notebooks exist; --replace explicitly clears outputs")
    for kind, chinese, path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(make(kind, chinese), path)


if __name__ == "__main__":
    main()
