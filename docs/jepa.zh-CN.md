# JEPA — V-JEPA 2 / 2.1 的 Probe 与监督微调

[English](jepa.md) | 简体中文

本独立路径将原生 V-JEPA 视频编码器适配为**单标签 clip 分类器**，提供冻结 encoder 的
linear/attentive probe、末层与全参数视频编码器微调、特征缓存、epoch 恢复和推理导出。
独立的 V-JEPA 2 遮挡潜表示训练见[自监督预训练指南](jepa-pretrain.zh-CN.md)与
[预训练 Notebook](../notebooks/jepa/03_pretrain.zh-CN.ipynb)。本页监督命令不执行自监督预训练；
动作条件世界模型、视频生成和机器人规划仍不在这些流程范围内。

先运行 [Probe Notebook](../notebooks/jepa/01_probe.zh-CN.ipynb)，再运行
[微调 Notebook](../notebooks/jepa/02_finetune.zh-CN.ipynb)。两者均有英文版，默认离线合成输入，
会执行两种原生后端。

## 安装与运行

```bash
python -m pip install -e '.[jepa,notebooks,dev,publish]'
python -m advai_notebooks.jepa validate --config configs/jepa/smoke.yaml
python -m advai_notebooks.jepa run --config configs/jepa/smoke.yaml
python -m advai_notebooks.jepa run --config configs/jepa/smoke_vjepa21.yaml
```

命令别名为 `advai-jepa`。本任务固定 Transformers 5.18.0，不与不兼容的 STT/TTS 环境混装。
2.1 原生编码器还依赖 PyTorch、timm 和 einops；本地视频使用 PyAV，不依赖上游 decord。
首版仅单进程、单设备 **fp32**，暂不提供 AMP、多卡或 LoRA。

| 配置 | 来源 | 更新策略 |
| --- | --- | --- |
| `smoke.yaml` | 随机原生 tiny V-JEPA 2 | 冻结 linear probe，缓存特征 |
| `smoke_finetune.yaml` / `smoke_full.yaml` | 同一 tiny 后端 | 末层 / full 视频编码器 |
| `smoke_vjepa21.yaml` | 随机原生 tiny V-JEPA 2.1 | 冻结 linear probe，缓存特征 |
| `smoke_vjepa21_finetune.yaml` / `smoke_vjepa21_full.yaml` | 同一 tiny 后端 | 末层 / full 视频编码器 |
| `vjepa2_probe.yaml` / `vjepa2_finetune.yaml` / `vjepa2_full.yaml` | 固定官方 HF V-JEPA 2 ViT-L | 真实模型模板 |
| `vjepa21_probe.yaml` / `vjepa21_finetune.yaml` / `vjepa21_full.yaml` | 显式本地官方 2.1 蒸馏 ViT-B 权重 | 真实模板，需填写 SHA256 |

设置 `model.head: attentive` 可使用另一种 probe。本项目的 attentive head 是小型可学习 query
交叉注意力分类器，**不是论文完整多层 probe 或 benchmark 流程**。Linear probe 使用最终层
token 的均值、可训练 LayerNorm 与线性分类器；从裸 encoder 初始化时，分类头均为新建参数。

## 原生后端边界

`backend: vjepa2` 调用 Transformers 原生 `VJEPA2Model.get_vision_features`。
监督训练不调用或更新 predictor，但为兼容原生文件仍在 V-JEPA 2 导出中保留它。
Tiny 也是真正的小型视频模型，不使用图片编码器冒充视频架构。

`backend: vjepa2_1` 使用固定 commit `204698b45b3712590f06245fbfba32d3be539812` 的
官方 2.1 encoder 源码，只修改包内 import 路径与废弃 timm 别名。来源和上游 MIT 许可证位于
`src/advai_notebooks/jepa/_vendor/`。不执行浮动 `torch.hub.load`、远程 Python、原始 predictor、
训练应用或上游下载器。可用 `python scripts/verify_jepa_vendor.py` 对比固定版本源码。

2.1 tiny 保留原生 12 个 block、独立 image/video patch embedding、modality embedding、
修正并插值的 RoPE、原生归一化，只缩小宽度。真实首版适配器明确针对**蒸馏 ViT-B**，
不兼容任意 giant/large checkpoint。小型蒸馏模型可用于下游训练，不代表原始 teacher/蒸馏训练
能在小显卡上复现。

真实 2.1 需显式下载[官方 ViT-B 权重](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt)
到 Git 外，用 `shasum -a 256 path/to/checkpoint.pt` 计算哈希，在复制后的模板填写
`model.id` 和 `model.checkpoint_sha256`。加载先校验哈希，使用
`torch.load(weights_only=True, mmap=True)`，清理已知前缀后严格匹配 `ema_encoder` 张量。
缺失/多余 key 都会失败，不会静默退回随机参数。原始文件约 1.66 GB，含 encoder 之外的张量；
训练后的分类导出不保留这些未使用训练张量。

## Clip 与类别契约

JSONL 一行一个已标注片段，选择本地有序 RGB 帧：

```json
{"id":"clip-1","group_id":"recording-1","split":"train","frames":["frames/0.png","frames/1.png","frames/2.png","frames/3.png"],"timestamps":[0.0,0.1,0.2,0.3],"label":"left"}
```

或本地视频的有界区间：

```json
{"id":"clip-2","group_id":"recording-2","split":"train","video":"videos/example.mp4","start_seconds":1.0,"end_seconds":3.0,"label":"right"}
```

- 媒体路径相对 JSONL 目录；拒绝绝对路径、父路径、缺失文件与逃逸 symlink。帧列表需时间戳
  对齐、有限、严格递增，且尺寸一致。视频使用 presentation timestamp。
- `model.classes` 明确规定输出顺序；每一类必须在 train 中出现，拒绝未知 label。
  train、validation、test 都不能为空。
- 先按原始录制/session/subject 分组，再切 clip。禁止同组、复用源帧、同一视频重叠区间、
  解码后完全相同的完整/采样片段跨 split。语义相似、重新压缩副本和错误分组仍需要业务检查。
- 按包含首尾的均匀帧索引采样 `model.num_frames` 帧，返回实际采样时间戳；不假定 FPS，
  也不把变帧率自动转成固定控制频率。
- 片段不足时拒绝，不重复或 padding。`max_decode_frames`、`max_frame_pixels`、
  `max_clip_seconds` 控制解码数量、单帧像素和时长。验证流式读取，不将整段视频同时放入内存；
  训练按需重新解码采样帧。

确定性预处理为 RGB → PIL bilinear 短边 resize → center crop → ImageNet 归一化。
V-JEPA 2 读取固定模型的 processor resize 配置；2.1 模板明确采用短边 438、crop 384。
无随机空间增强或多视角评估，这是本项目声明的适配配方，不复现上游全部评估 transforms。
真实模板采用 16 帧而非原始 64 帧配置，不能直接引用论文 benchmark 成绩。

## Probe、末层与全参数训练

`training.mode` 明确决定更新范围：

- `probe`：encoder 冻结，head 训练时 encoder 仍为 eval；支持 linear 和 attentive。
- `last_blocks`：仅最后 `training.last_blocks` 个 block、最终输出归一化和 head 更新；此前层冻结/eval。
- `full`：更新所有视频路径实际使用的 encoder 参数与 head。V-JEPA 2 未使用的 predictor，
  以及 2.1 未使用的图片 tokenizer/SSL readout 参数仍冻结。

编码器微调支持 `gradient_checkpointing: true`。按 clip 加权的 validation NLL 选模，
包含 epoch zero；test 只报告。Accuracy、macro F1 为补充指标，macro F1 包含所有配置类别，
无真值/预测支持的类别记零。混淆矩阵行是真值、列是预测。NLL 是监督 CE，**不是 JEPA 遮挡预测
损失或世界建模能力证明**。报告/导出记录真实总参数及 encoder/head 可训练参数数。

### 冻结特征缓存

`data.cache_features: true` 仅允许用于 `probe`。缓存 key 绑定 encoder 权重字节、采样像素、
预处理、时序长度、表示类型、源码和相关依赖版本；变更产生新 key，来源不符或张量损坏会报错。
Linear probe 每 clip 缓存均值向量，attentive probe 缓存完整 token，后者占用更多磁盘。
默认位于被忽略的 `outputs/`，不进入推理/发布包。特征也可能暴露私有视觉信息，应按数据保护。

## 微调已有 Probe 与断点恢复

`model.id` 指向完整 JEPA 导出，可在 backend、类别顺序、head、clip 语义相同时保留现有
encoder/head，再更换训练 mode。要更换类别或重建 head，明确指向导出的 `encoder/`。
两种情况都使用**新的输出目录**。

```bash
python -m advai_notebooks.jepa run --config configs/jepa/smoke_finetune.yaml
python -m advai_notebooks.jepa run --config configs/jepa/smoke_finetune.yaml \
  --resume outputs/jepa/smoke_finetune/latest
python -m advai_notebooks.jepa evaluate --config configs/jepa/smoke_finetune.yaml \
  --checkpoint outputs/jepa/smoke_finetune/export --output outputs/jepa/test.json
```

`latest` 指向原子完成的 epoch checkpoint，包含原生 encoder/head、optimizer、RNG。
配置、数据/媒体、相关源码与依赖必须不变；部分 epoch 从上一完整边界重跑。
推理导出不含续训状态。CPU 测试核对中断/不中断权重一致；CUDA/MPS 恢复需目标硬件验证。

## 特征、分类、导出与发布

```python
from advai_notebooks.jepa.model import JEPAModel

model = JEPAModel.load("outputs/jepa/smoke/export")
clip = {"root": "data/sample/jepa", "frames": [f"frames/clip-11-{i}.ppm" for i in range(4)],
        "timestamps": [0.0, 0.1, 0.2, 0.3]}
features = model.extract(clip)
prediction = model.predict(clip)
```

`extract` 返回最终层视频 token 均值、token shape 和时间戳，不是已对齐文本的 CLIP 向量。
`predict` 返回类别与未经校准的概率。CLI extract/predict 使用 `--checkpoint`、JSON 请求列表
`--input`、`--output`；export 复制到新/空目录。导出包含 `encoder/`、`head.safetensors`、
`advai_metadata.json`，保留类别、预处理、时序与来源。V-JEPA 2 encoder 可用原生 Transformers
加载；2.1 由固定原生适配器加载，不伪装成 V-JEPA 2 配置。

```bash
python -m advai_notebooks.jepa publish --export-dir outputs/jepa/smoke/export \
  --repo-id your-org/jepa-classifier --dry-run
```

离线预览白名单过滤并重载产物，不上传 clip、标注数据、缓存、optimizer 或日志。
默认私有；移除 `--dry-run` 才会发布，训练/Notebook 不自动上传。保留上游版权，
分别核查权重和数据许可；本仓库 MIT 不替代上游许可。

## 验证范围

默认是 12 个四帧合成 RGB 片段，不是真实视频。原生 tiny 测试覆盖实际梯度、冻结/末层/full
更新范围、缓存一致性与失效、本地视频解码、标签/媒体约束、epoch 精确恢复、推理重载、
原生张量加载与离线发布。2.1 源码对比与缩宽生命周期测试分开验证。
真实预训练 GPU 微调、免费 Colab 适配、AMP、领域精度与规划成功率**尚未建立**；
合成 NLL 下降不是质量声明。

官方参考：[V-JEPA 2/2.1 仓库](https://github.com/facebookresearch/vjepa2)、
[V-JEPA 2 Transformers](https://huggingface.co/docs/transformers/model_doc/vjepa2)、
[V-JEPA 2.1 论文](https://arxiv.org/abs/2603.14482)。
