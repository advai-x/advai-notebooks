# JEPA：原生视频 Probe 与微调

[English](README.md) | 简体中文

- [01_probe.zh-CN.ipynb](01_probe.zh-CN.ipynb)：原生 V-JEPA 2 / 2.1 冻结 probe、
  绑定内容的特征缓存、断点恢复、留出评估与推理导出。
- [02_finetune.zh-CN.ipynb](02_finetune.zh-CN.ipynb)：保留完整已训练分类器的 encoder/head，
  在新实验中更新末层或 full 视频编码器。

教程调用与 CLI 相同的实现，默认 CPU/fp32、随机原生小模型与合成 RGB 片段。
这是监督下游分类，不是 JEPA 自监督预训练、视频生成或机器人规划；真实数据与目标硬件需另行验证。
见[完整指南](../../docs/jepa.zh-CN.md)。
