# JEPA: pretraining, video probes and fine-tuning

English | [简体中文](README.zh-CN.md)

- [01_probe.ipynb](01_probe.ipynb): V-JEPA 2 / 2.1 frozen linear/attentive probes,
  content-bound feature caches, recovery, held-out evaluation and inference exports.
- [02_finetune.ipynb](02_finetune.ipynb): preserve a trained classifier's encoder/head,
  then adapt the last blocks or full video encoder in a new experiment.
- [03_pretrain.ipynb](03_pretrain.ipynb): V-JEPA 2 masked latent prediction, EMA
  teacher, epoch recovery, domain continuation and an actual frozen-probe handoff.

All have Chinese companions and call the CLI's implementation. Defaults are
CPU/fp32, native random small encoders and synthetic RGB clips. The first two are
supervised downstream tasks; the third uses unlabeled clips for V-JEPA 2 SSL.
Real presets need authorized data and target-hardware validation. Read the
[supervised guide](../../docs/jepa.md) / [pretraining guide](../../docs/jepa-pretrain.md).

```bash
python -m pip install -e '.[jepa,notebooks,publish]'
python -m advai_notebooks.jepa run --config configs/jepa/smoke.yaml
```
