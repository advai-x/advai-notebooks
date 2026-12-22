# V-JEPA 2 自监督预训练

[English](jepa-pretrain.md) | 简体中文

使用**无标签本地视频片段**训练原生 V-JEPA 2 encoder 和 predictor，并通过 EMA 更新 teacher。
支持随机小模型从零训练，以及加载完整预训练权重开展领域继续预训练；导出的 encoder 可直接进入
已有 [Probe / 监督微调](jepa.zh-CN.md)流程。本实现提供有界的教学与实验配方，不复现 Meta 的
大规模数据组合、训练预算或论文成绩。

先运行[中文 Notebook](../notebooks/jepa/03_pretrain.zh-CN.ipynb) / [英文版](../notebooks/jepa/03_pretrain.ipynb)。
教程在合成片段上执行从零训练、中断恢复、领域初始化和实际下游 probe。继续训练示例复用同一份合成
数据验证机制；验证领域适配效果需要独立的真实领域语料。

## 安装与运行

```bash
python -m pip install -e '.[jepa,notebooks,dev]'
python -m advai_notebooks.jepa.pretrain validate --config configs/jepa/pretrain/smoke.yaml
python -m advai_notebooks.jepa.pretrain run --config configs/jepa/pretrain/smoke.yaml
python -m advai_notebooks.jepa.pretrain run --config configs/jepa/pretrain/continue_smoke.yaml
```

CLI 别名为 `advai-jepa-pretrain`，现有 editable 安装未刷新时也可以直接调用模块。
仍使用 `jepa` extra，固定 Transformers 5.18.0，不与 STT/TTS 的不兼容环境混装。训练不上传数据、模型或诊断。

| 配置 | 用途 |
| --- | --- |
| `smoke.yaml` | 原生随机 tiny student/predictor，teacher 从 student 复制，CPU fp32 |
| `continue_smoke.yaml` | 从 smoke 的完整 SSL bundle 初始化新实验 |
| `scratch_small.yaml` | 可配置的小型原生架构，CUDA bf16 模板 |
| `domain_vjepa2.yaml` | 固定官方 V-JEPA 2 ViT-L，CUDA bf16 领域模板 |

真实模板复制到被忽略的 `configs/local/`，修改媒体/输出路径并使用 `--root .`。长训前实际测量显存。
`max_weight_memory_gb` 只检查 fp32 student、predictor、EMA teacher 的权重；optimizer、梯度、
激活与 CPU 导出暂存需要额外内存。首版支持单设备 fp32、CUDA bf16；不提供 fp16、多卡、
图像/视频混训、V-JEPA 2.1 dense/deep supervision 或动作条件训练。BF16 的主参数与 EMA 保持 fp32，不使用 loss scaler。

## 目标与信息边界

同一增强视频分两路：student 仅接收可见 patch，predictor 结合目标位置预测隐藏位置表示；
teacher 读取完整增强视频，在 no-grad 下生成逐特征通道归一化的目标。损失为被预测 token/通道的
平均绝对误差（latent L1），不使用类别、像素重建标签、文本或负样本。

**不能直接使用当前 HF 默认 forward 加 mask 来代替 SSL 训练。** 固定版本会先运行完整 encoder，
再选择 predictor context。本适配器在第一层 student attention 前移除隐藏 patch embedding，
并向原生 transformer block 传递原始时空位置用于 RoPE。测试改变隐藏 patch 像素，要求 student
预测完全不变，同时 teacher 的完整表示发生变化。网络组件与原生权重格式仍是 Transformers V-JEPA 2；
SSL 组装由项目实现。

首版使用一种 mask family 和原生 predictor 默认 mask-token slot，不复现官方多 family、多 clip 调度。
原生 mask-token bank 是单个 Parameter；未选中的 slot 虽没有数据梯度，仍可能受到 optimizer weight decay。

## 无标签片段与增强

使用独立 JSONL，不包含 `label` 或其他监督字段：

```json
{"id":"clip-1","group_id":"recording-1","split":"train","frames":["frames/0.png","frames/1.png","frames/2.png","frames/3.png"],"timestamps":[0.0,0.1,0.2,0.3]}
```

本地视频同样支持 `video`、`start_seconds`、`end_seconds`，详见[片段契约](jepa.zh-CN.md)。
train、validation、test 均非空；禁止重复 ID、同源组、相同解码片段、复用源帧或同视频重叠区间跨 split。
先按录制/session 分组再切片；重压缩和语义近重复仍需人工治理。相对路径、像素、时长和解码数量沿用现有边界。
validation/test 不更新 student 或 teacher。

`data.candidate_frames` 在声明片段内均匀采样有序候选帧；训练再从候选序列随机选择连续的
`model.num_frames` 窗口。候选帧多于实际输入帧才会产生时序变化，tiny 四帧样例只有一个窗口。
这不是固定 FPS 重采样。

训练中每个 clip 的全部帧共享同一个 random resized crop 与水平翻转决定，student/teacher 共享相同结果。
validation/test 使用中心时序窗口、保存的短边 resize 和中心 crop。RGB、PIL bilinear、ImageNet 归一化明确固定。

mask 按 tubelet/patch 网格采样连续时空块，配置面积、时长、宽高比和块数。隐藏块并集始终不进入 student。
同 batch 的 context/target 分别截断到最短列表，不做 token padding；被截掉的 target 也不会重新暴露给 student。
生成空/全遮挡时有限次重试，仍失败则报错。验证 mask 使用 split、clip ID 与 `evaluation.mask_seed`
派生的独立 generator，不消耗训练 RNG。比较诊断时固定验证 batching 与配置。

## 从零与领域继续预训练

`model.initialization: scratch` 根据 encoder/predictor 宽度、深度、head、patch 等字段创建原生网络，
不能设置 `id`/`revision`；teacher 初始等于 student encoder。默认小模型为随机参数。CUDA small 模板
是教学架构，不是官方预训练权重或已测质量结果。

`model.initialization: pretrained` 支持两种来源：

- **完整 SSL bundle**（`pretrain_export/`）：分别保留 student encoder、predictor、teacher，
  用于新领域、数据与训练计划，crop 和输入帧数需一致。
- **原生 VJEPA2Model 本地目录或固定 Hub revision**：加载 encoder/predictor，复制 encoder 初始化新 teacher。
  缺失、多余或不匹配的网络张量失败，不静默新建 predictor。原生推理导出是初始化来源，不恢复旧 optimizer。

真实模板固定 `facebook/vjepa2-vitl-fpc64-256` 的
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`，采用 16 帧及明确简化的 mask/增强配方，
不是论文原始设置。架构字段控制 scratch；原生来源保留自身架构。加载成功不等于已验证训练质量。

## 优化、调度与恢复

student/predictor 反向传播，teacher 冻结并保持 eval。梯度累积按实际预测 token 数加权，包含末尾不完整
batch/累积窗口。梯度有限才裁剪并更新；EMA 每次成功 optimizer update 后更新一次，使用更新后的 student。
失败步骤不推进 EMA 或调度位置。

学习率为可选线性 warmup + cosine decay 到 `min_lr_ratio`，EMA 从 `ema_start` 线性到 `ema_end`；
两者按已完成 optimizer step，而非 microbatch 计数。Gradient checkpointing 使用 non-reentrant 原生 block/predictor 重算。

```bash
python -m advai_notebooks.jepa.pretrain run \
  --config configs/jepa/pretrain/smoke.yaml \
  --resume outputs/jepa/pretrain/smoke/latest
```

原子 epoch checkpoint 包含三套网络、optimizer、global step、history 和 Python/NumPy/Torch/设备 RNG。
epoch zero 也保存边界，可恢复首轮中断；未完成 epoch 从上一完整边界重放。配置、媒体指纹、依赖、设备和源码必须一致。
更改 epoch 总预算应开启新实验。CPU 测试核对含随机增强、mask、stochastic depth 和 gradient checkpointing
的中断/不中断权重及 history 一致；CUDA/BF16 恢复需要目标硬件验证，不承诺跨设备逐位一致。

## 诊断、导出与下游评估

validation/test 报告 target-token 加权 `latent_l1`、clip/target 数量、teacher token 特征标准差与
clip 均值表示标准差。这些用于漂移/塌缩诊断；loss 下降不证明表示更好，方差正常也不能排除所有塌缩。
teacher 持续变化，不同 epoch/实验的 SSL loss 没有固定不变的目标。默认导出**固定预算完成后的 EMA encoder**，
不按最低移动目标 loss 选模。test 只报告。

```bash
python -m advai_notebooks.jepa.pretrain evaluate \
  --config configs/jepa/pretrain/smoke.yaml \
  --checkpoint outputs/jepa/pretrain/smoke/pretrain_export \
  --split test --output outputs/jepa/pretrain/test.json
python -m advai_notebooks.jepa.pretrain export \
  --checkpoint outputs/jepa/pretrain/smoke/pretrain_export \
  --encoder teacher --output outputs/jepa/pretrain/teacher-native
```

`pretrain_export/` 是新 SSL 实验使用的完整三网络 bundle。报告的 `encoder_export` 指向
`exports/epoch-N/` 原生 HF 目录，含 EMA encoder、保留的已训练 student predictor、预处理与来源。
predictor 保留用于原生兼容，encoder 可显式选 `teacher`（默认）或 `student`。二者都不包含 optimizer 恢复状态、原始视频或数据集。

下游 probe 的 `model.id` 指向 `encoder_export`，匹配 `num_frames`/`crop_size`，配置类别和标注片段，
使用新输出/缓存目录。之后用完整 probe 导出进行 `last_blocks` / `full` 监督微调。下游测试录制不得进入 SSL train。
效果对比固定标注预算、划分、head、训练预算；真实数据多 seed 评估后才能声明收益。

## 验证范围与来源

原生 tiny CPU 测试覆盖隐藏像素隔离、真实梯度、EMA 顺序、失败步骤、调度、精确恢复、严格来源加载、
媒体约束、CLI，以及实际 SSL → 原生 encoder → probe → 微调。Notebook 保存合成诊断图。
真实预训练权重的 GPU 训练、BF16 显存/质量和免费 Colab 适配仍需单独测量。

来源：[官方训练](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa/train.py)、
[官方遮挡](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/masks/multiseq_multiblock3d.py)、
[固定 Transformers 组件](https://github.com/huggingface/transformers/blob/v5.18.0/src/transformers/models/vjepa2/modeling_vjepa2.py)。
网络组件通过已安装库调用，本项目实现有界的 mask/训练组装；模型与数据许可证需分别检查。
