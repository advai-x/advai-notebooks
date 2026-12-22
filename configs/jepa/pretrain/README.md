# V-JEPA 2 self-supervised configurations

See the [English guide](../../../docs/jepa-pretrain.md) /
[中文指南](../../../docs/jepa-pretrain.zh-CN.md).

- `smoke.yaml`: native random small SSL training, CPU fp32, unlabeled synthetic clips.
- `continue_smoke.yaml`: initialize a new experiment from the first run's complete bundle.
- `scratch_small.yaml`: configurable educational architecture, CUDA bf16 template.
- `domain_vjepa2.yaml`: immutable official ViT-L weights, CUDA bf16 domain template.

Copy real templates to ignored `configs/local/`, replace data/output paths and use
`--root .`. Weight budgets include student/predictor/EMA teacher, not peak memory.
Real pretrained CUDA/BF16 runs and free-Colab fit require target-hardware measurements.
Changing domains starts a new experiment; `--resume` preserves the original data,
schedule and completed-epoch optimizer state.
