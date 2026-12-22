"""Scaffold bilingual V-JEPA 2 SSL tutorials; explicit replacement clears outputs."""

import argparse
import textwrap
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def make(chinese=False):
    cells = []

    def prose(english, translated):
        cells.append(nbf.v4.new_markdown_cell(translated if chinese else english))

    def code(source):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip()))

    prose(
        "# V-JEPA 2: Self-supervised pretraining\n\nEnglish | [简体中文](03_pretrain.zh-CN.ipynb)\n\n"
        "## Goal\n\nTrain on unlabeled clips from scratch, recover an interrupted run, initialize "
        "a new domain experiment, and pass the EMA encoder into a frozen classification probe. "
        "The defaults use native random tiny networks and synthetic moving squares. They validate "
        "the engineering workflow, not natural-video quality or gains from domain adaptation. "
        "See the [full recipe](../../docs/jepa-pretrain.md) for source pins and limitations.",
        "# V-JEPA 2：自监督预训练\n\n[English](03_pretrain.ipynb) | 简体中文\n\n"
        "## Goal / 目标\n\n在无标签片段上从零训练，恢复中断实验，初始化新的领域实验，再将 EMA encoder "
        "交给冻结分类 probe。默认使用原生随机 tiny 网络与移动色块，只验证工程流程，不证明真实视频质量或领域收益。"
        "完整来源与边界见[配方指南](../../docs/jepa-pretrain.zh-CN.md)。",
    )
    prose(
        "## Setup\n\nUse `.[jepa,notebooks,dev]` in a separate kernel from STT/TTS. "
        "The next cell installs only in Colab. Defaults need no model-weight download and never "
        "upload anything. Local kernels need the package/extras installed first.",
        "## Setup / 环境\n\nKernel 安装 `.[jepa,notebooks,dev]`，与 STT/TTS 分开。下一格仅在 Colab 安装；"
        "本地需预先安装依赖。默认不下载模型权重、不上传任何内容。",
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
                            f"{ROOT}[jepa,notebooks,dev]"], check=True)
        else:
            ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                        if (p / "pyproject.toml").is_file())
        print("Native V-JEPA 2 SSL tutorial; offline synthetic defaults.")
    """)
    prose(
        "### Parameters\n\nEach execution creates new outputs. The teacher reads the complete augmented "
        "clip; student attention receives only visible patches. Predictor targets are latent features, "
        "not labels or pixels. CPU fp32 is the tested default; real CUDA bf16 templates require hardware validation.",
        "### 参数\n\n每次执行使用新输出。Teacher 读取完整增强视频，student attention 只接收可见 patch；"
        "predictor 预测潜特征，不预测类别或像素。默认 CPU fp32；真实 CUDA bf16 模板需硬件验证。",
    )
    code("""
        import copy
        import json
        import uuid
        import torch
        import matplotlib.pyplot as plt
        from IPython.display import Markdown, display
        from transformers.utils import logging as hf_logging
        from advai_notebooks.common.runtime import setup
        from advai_notebooks.jepa.pretrain.config import load_config
        from advai_notebooks.jepa.pretrain.data import load_data
        from advai_notebooks.jepa.pretrain.inputs import inputs
        from advai_notebooks.jepa.pretrain.masking import sample_masks
        from advai_notebooks.jepa.pretrain.model import PretrainModel
        from advai_notebooks.jepa.pretrain.pipeline import run

        hf_logging.disable_progress_bar()
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
        run_id = uuid.uuid4().hex[:8]
        cfg = load_config(ROOT / "configs/jepa/pretrain/smoke.yaml", ROOT)
        cfg.output_dir = f"outputs/jepa/pretrain/tutorial-{run_id}"
        rows, summary = load_data(cfg)
        model = PretrainModel(cfg.model, setup(cfg), cfg.root)
        print({"splits": summary["splits"], "labels_used": summary["labels_used"],
               "patch_grid": model.grid, "parameters": model.inventory()})
    """)
    prose(
        "## Steps\n\n### 1. Inspect visible and hidden patches\n\nColors overlay actual augmented "
        "input pixels. One block spans two consecutive frames (tubelet size 2). Native RoPE uses "
        "the original token indices after hidden tokens are removed. The preview has its own mask RNG.",
        "## Steps / 步骤\n\n### 1. 检查可见与隐藏 patch\n\n颜色覆盖实际增强后的输入像素。一个 tubelet "
        "覆盖连续两帧；移除隐藏 token 后，原生 RoPE 仍使用原始位置。预览使用独立 mask RNG。",
    )
    code("""
        preview = inputs(rows["train"][:1], cfg, model.processing, model.device, training=True)
        context, target = sample_masks(1, model.grid, cfg.masking, torch.Generator().manual_seed(7))
        hidden = torch.zeros(model.grid).flatten()
        hidden[target[0]] = 1
        hidden = hidden.reshape(model.grid)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        fig, axes = plt.subplots(1, cfg.model.num_frames, figsize=(8, 2.5), layout="constrained")
        for index, axis in enumerate(axes):
            rgb = (preview[0, index].cpu() * std + mean).permute(1, 2, 0).clamp(0, 1)
            axis.imshow(rgb, extent=(0, 2, 2, 0))
            axis.imshow(hidden[index // 2], cmap="Reds", vmin=0, vmax=1,
                        alpha=0.38, extent=(0, 2, 2, 0), interpolation="nearest")
            axis.set(title=f"Frame {index}", xticks=[], yticks=[])
        fig.suptitle("Actual augmented synthetic clip · red = prediction target")
        plt.show()
        print({"visible_indices": context.tolist(), "target_indices": target.tolist()})
    """)
    prose(
        "### 2. Check the information boundary\n\nChanging hidden patch pixels must not change "
        "student predictions. It may change teacher targets, since the teacher intentionally sees the full clip.",
        "### 2. 检查信息边界\n\n改变隐藏 patch 像素不能改变 student 预测；teacher 有意读取完整片段，目标可以随之改变。",
    )
    code("""
        model.train(False)
        changed = preview.clone()
        patch = model.student.config.patch_size
        for token in target[0].tolist():
            time = token // (model.grid[1] * model.grid[2])
            height = (token // model.grid[2]) % model.grid[1]
            width = token % model.grid[2]
            changed[:, time*2:(time+1)*2, :, height*patch:(height+1)*patch,
                    width*patch:(width+1)*patch] += 3
        with torch.no_grad():
            a = model.predict_targets(preview, context, target)
            b = model.predict_targets(changed, context, target)
        assert torch.equal(a, b)
        assert model.inventory()["teacher_trainable"] == 0
        print("Hidden-pixel isolation passed; EMA teacher is gradient-free.")
        del model
    """)
    prose(
        "### 3. Train, interrupt and resume\n\nEMA and schedules advance once per successful optimizer "
        "update, after accumulation. Completed-epoch checkpoints include all networks, optimizer and RNG. "
        "This callback intentionally interrupts after the first checkpoint; the next call resumes it.",
        "### 3. 训练、中断与恢复\n\n梯度累积后，每次成功 optimizer update 才推进 EMA 与调度。完整 epoch "
        "保存全部网络、optimizer 和 RNG。回调在第一轮 checkpoint 后模拟中断，随后恢复。",
    )
    code("""
        def stop_after_first_epoch(epoch, state):
            if epoch == 1:
                raise InterruptedError("Complete epoch-one SSL checkpoint saved")

        try:
            run(cfg, callbacks=(stop_after_first_epoch,))
        except InterruptedError as error:
            print(str(error))
        report = run(cfg, resume=cfg.path(cfg.output_dir) / "latest")
        assert report["epoch"] == 2 and report["global_step"] == 4
        print({"completed_epochs": report["epoch"], "optimizer_steps": report["global_step"],
               "export_policy": report["export_policy"]})
    """)
    prose(
        "### 4. Inspect prediction error and representation spread\n\nThese values come from fixed "
        "validation masks and center crops. The teacher evolves: lower loss does not establish better "
        "representations. Feature spread is one collapse diagnostic, not a quality score. Export follows "
        "the fixed training budget rather than minimum validation loss.",
        "### 4. 检查预测误差与特征分散程度\n\n验证使用固定 mask 与中心 crop。Teacher 持续变化，loss 降低 "
        "不证明表征更好；特征分散程度仅是一种塌缩诊断，不是质量分数。按固定预算完成训练后导出，不按最低验证 loss 选模。",
    )
    code("""
        baseline = json.loads((cfg.path(cfg.output_dir) / "baseline_validation.json").read_text())
        diagnostics = [baseline] + [x["validation"] for x in report["history"]]
        epochs = list(range(len(diagnostics)))
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
        axes[0].plot(epochs, [x["latent_l1"] for x in diagnostics], color="#176EAA", marker="o")
        axes[0].set(xlabel="Completed epoch (0 = baseline)", ylabel="Mean absolute latent error",
                    title="Moving-target SSL diagnostic", xticks=epochs)
        for key, label, color, marker in (("teacher_feature_std", "Token features", "#176EAA", "o"),
                                         ("teacher_pooled_std", "Clip means", "#A64B12", "s")):
            axes[1].plot(epochs, [x[key] for x in diagnostics], label=label, color=color, marker=marker)
        axes[1].set(xlabel="Completed epoch", ylabel="Mean per-channel standard deviation",
                    title="Teacher representation spread", xticks=epochs)
        axes[1].legend(frameon=False)
        for axis in axes:
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Synthetic fixed-mask validation · not a quality benchmark")
        plt.show()
        display(Markdown(f"Final held-out diagnostics: **{report['test']['n_clips']} clips**, "
                         f"latent L1 **{report['test']['latent_l1']:.4f}**. "
                         "No downstream improvement is established by this number."))
    """)
    prose(
        "### 5. Initialize a new domain experiment\n\nA complete SSL bundle preserves student, "
        "predictor and teacher separately; a new optimizer/schedule starts. This is initialization, "
        "not resume. Here the data is deliberately unchanged synthetic input; replace it with "
        "properly split domain clips for a real adaptation experiment.",
        "### 5. 初始化新的领域实验\n\n完整 SSL bundle 分别保留 student、predictor、teacher，新建 optimizer "
        "和调度。这是初始化，不是 resume。这里仍使用原合成数据；真实领域实验需换成正确划分的领域片段。",
    )
    code("""
        domain = copy.deepcopy(cfg)
        domain.output_dir += "-domain"
        domain.model.initialization = "pretrained"
        domain.model.id = report["pretrain_export"]
        domain.training.learning_rate /= 10
        domain.training.gradient_checkpointing = True
        previous = PretrainModel.load(report["pretrain_export"])
        initialized = PretrainModel(domain.model, "cpu", ROOT)
        for old, new in ((previous.student, initialized.student), (previous.teacher, initialized.teacher)):
            assert all(torch.equal(value, new.state_dict()[name]) for name, value in old.state_dict().items())
        del previous, initialized
        domain_report = run(domain)
        print({"domain_steps": domain_report["global_step"], "initialization": "all three networks preserved"})
    """)
    prose(
        "## Checks\n\n### 6. Hand off the EMA encoder to a frozen probe\n\nThe native export carries "
        "preprocessing and encoder provenance. Only the probe uses labels; its test recordings were "
        "not in SSL training. Small synthetic fixtures only verify the handoff. For quality assessment "
        "compare against the original encoder with identical label/split/head/training budgets and multiple seeds.",
        "## Checks / 检查\n\n### 6. 将 EMA encoder 交给冻结 Probe\n\n原生导出保留预处理与来源。仅 probe "
        "使用标签，其测试录制未进入 SSL train。合成数据只验证交接；真实评估要固定标签/划分/head/训练预算，"
        "多 seed 对比原 encoder。",
    )
    code("""
        from advai_notebooks.jepa.config import load_config as load_probe_config
        from advai_notebooks.jepa.model import JEPAModel
        from advai_notebooks.jepa.pipeline import run as run_probe

        probe = load_probe_config(ROOT / "configs/jepa/smoke.yaml", ROOT)
        probe.model.id = domain_report["encoder_export"]
        probe.output_dir = cfg.output_dir + "-probe"
        probe.data.cache_dir = cfg.output_dir + "-probe-features"
        encoder = PretrainModel.load(domain_report["pretrain_export"])
        classifier = JEPAModel(probe.model, "cpu", ROOT, probe.training)
        assert all(torch.equal(value, classifier.model.encoder.encoder.state_dict()[name])
                   for name, value in encoder.teacher.state_dict().items())
        assert classifier.inventory()["trainable_encoder_parameters"] == 0
        probe_report = run_probe(probe)
        print({"probe_test_clips": probe_report["finetuned_test"]["n_samples"],
               "frozen_encoder": True, "handoff": "native EMA encoder, preserved weights"})
    """)
    prose(
        "## Next Steps\n\nUse `scratch_small.yaml` or pinned `domain_vjepa2.yaml` with actual unlabeled "
        "domain data on measured hardware. CUDA bf16, optimizer/EMA memory and free-Colab fit need "
        "target-hardware validation; the CPU examples do not establish them. Checkpoint with `latest` "
        "to recover the same experiment; use `pretrain_export` to initialize a new one. Pass the trained "
        "probe export into existing last-block/full fine-tuning. V-JEPA 2.1 dense/deep supervision, "
        "multi-GPU and action-conditioned training remain separate future recipes.",
        "## Next Steps / 下一步\n\n在实测硬件上使用 `scratch_small.yaml` 或固定 `domain_vjepa2.yaml`，"
        "替换为真实无标签领域数据。CUDA bf16、optimizer/EMA 内存和免费 Colab 适配需单独验证。"
        "同一实验恢复使用 latest，新实验初始化使用 pretrain_export。训练后的完整 probe 可进入已有末层/full 微调。"
        "V-JEPA 2.1 dense/deep supervision、多卡和动作条件训练后续单独扩展。",
    )
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    for chinese in (False, True):
        path = (
            ROOT
            / "notebooks/jepa"
            / ("03_pretrain.zh-CN.ipynb" if chinese else "03_pretrain.ipynb")
        )
        if path.exists() and not args.replace:
            raise ValueError(f"Notebook exists; --replace explicitly clears outputs: {path}")
        notebook = make(chinese)
        nbf.validate(notebook)
        path.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(notebook, path)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
