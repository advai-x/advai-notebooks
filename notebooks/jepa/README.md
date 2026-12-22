# JEPA: native video probes and fine-tuning

English | [简体中文](README.zh-CN.md)

- [01_probe.ipynb](01_probe.ipynb): V-JEPA 2 / 2.1 frozen linear/attentive probes,
  content-bound feature caches, recovery, held-out evaluation and inference exports.
- [02_finetune.ipynb](02_finetune.ipynb): preserve a trained classifier's encoder/head,
  then adapt the last blocks or full video encoder in a new experiment.

Both have Chinese companions and call the CLI's implementation. Defaults are
CPU/fp32, native random small encoders and synthetic RGB clips. These supervised
downstream tasks are not JEPA self-supervised pretraining, video generation or
robot planning. Real presets need authorized data and target-hardware validation.
Read the [full guide](../../docs/jepa.md).

```bash
python -m pip install -e '.[jepa,notebooks,publish]'
python -m advai_notebooks.jepa run --config configs/jepa/smoke.yaml
```
