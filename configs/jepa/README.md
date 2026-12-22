# JEPA configurations

See the [full guide](../../docs/jepa.md) / [中文指南](../../docs/jepa.zh-CN.md).

`smoke*.yaml` presets use native random small V-JEPA 2 / 2.1, with frozen probes,
last-block adaptation and full video-encoder updates. `model.head: attentive`
selects the learned-query alternative. Feature caches are valid only for probes.

`vjepa2_*.yaml` pins official HF ViT-L weights. `vjepa21_*.yaml` requires a local
official distilled ViT-B `.pt` checkpoint and its SHA256. Fill
`model.checkpoint_sha256` before use. Copy templates into ignored `configs/local/`,
replace classes/data/output paths and use `--root .`. Real presets are not measured
GPU/Colab training results. These supervised presets use single-device fp32;
LoRA, quantization and action-conditioned planning are not implemented.

[pretrain/](pretrain/README.md) provides a separate V-JEPA 2 self-supervised objective,
with scratch/domain presets, an EMA teacher, single-device fp32 and CUDA bf16 templates.
