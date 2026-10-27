# Demo 模型与 Dataset 关联

[English](datasets.md) | 简体中文

> 2026-10-26 已核对七组现用模型/Dataset 均公开，Dataset 的原 `demo-v1` SHA 保持不变。
> 历史共享检索 Dataset 当前凭据下返回 HTTP 404，无法核验其可用性；访问策略独立于数据版本。
> 详情见 [卡片维护记录](releases/20261026-hub-card-maintenance.json)。

目前已发布的七个模型分别对应七份 Hugging Face Dataset，模型卡与数据卡均使用英文。
Embedding 与 Ranker 的 Dataset 仓库、训练样本和版本分别维护。
两份包各自包含完整的评估基准副本，加载时不依赖另一个 Dataset；当前 demo 基准内容相同。

| 模型 | Dataset | 训练配置 |
|---|---|---|
| `widebluesky/wbs-embedding-demo` | [widebluesky/wbs-embedding-demo](https://huggingface.co/datasets/widebluesky/wbs-embedding-demo) | `embedding_training` |
| `widebluesky/wbs-ranker-demo` | [widebluesky/wbs-ranker-demo](https://huggingface.co/datasets/widebluesky/wbs-ranker-demo) | `ranker_training` |
| `widebluesky/wbs-decision-demo` | [widebluesky/wbs-decision-demo](https://huggingface.co/datasets/widebluesky/wbs-decision-demo) | `triage` |
| `widebluesky/wbs-llm-base-demo` | [widebluesky/wbs-llm-base-demo](https://huggingface.co/datasets/widebluesky/wbs-llm-base-demo) | `base` |
| `widebluesky/wbs-llm-instruct-demo` | [widebluesky/wbs-llm-instruct-demo](https://huggingface.co/datasets/widebluesky/wbs-llm-instruct-demo) | `instruct` |
| `widebluesky/wbs-llm-ppo-demo` | [widebluesky/wbs-llm-ppo-demo](https://huggingface.co/datasets/widebluesky/wbs-llm-ppo-demo) | `ppo` |
| `widebluesky/wbs-llm-grpo-demo` | [widebluesky/wbs-llm-grpo-demo](https://huggingface.co/datasets/widebluesky/wbs-llm-grpo-demo) | `grpo` |

## 数据版本

各 Dataset 的 `demo-v1` 标签固定到下列已验证提交；模型卡正文也记录这些 SHA。

| Dataset | 固定提交 |
|---|---|
| `widebluesky/wbs-embedding-demo` | `d5d422450670f840377c9f8bb3b11b7919cdadfa` |
| `widebluesky/wbs-ranker-demo` | `356d77b9736aa8185480751a9e849d60cfebb6e5` |
| `widebluesky/wbs-decision-demo` | `ccdf91daf6b2810dbf63eda37e69dd2ab3af8f6c` |
| `widebluesky/wbs-llm-base-demo` | `de84c42b70656ff5875602b1abf829c8b2c962f9` |
| `widebluesky/wbs-llm-instruct-demo` | `21213b40998690495308dac1dae09d669846579b` |
| `widebluesky/wbs-llm-ppo-demo` | `5b621b1b02f8f097a2036c0aa0f915e4df5b8e31` |
| `widebluesky/wbs-llm-grpo-demo` | `3246400626f9c419fd1eaa4b36a1594b53089be2` |

模型主分支的英文模型卡通过标准 `datasets` 元数据字段关联上述仓库，并提供固定数据版本和加载示例。
此前五个模型的 Dataset 关联更新只修改模型卡和 README 校验记录，原有模型 `demo-v1` 标签保持原提交。
PPO/GRPO 本次发布训练后的完整模型及各自 Dataset，并在模型卡关联固定数据 SHA。
Dataset 和模型可以使用相同 repo ID，但 repo_type 不同；
Dataset 页面 URL 必须包含 `/datasets/`。

## 加载与项目训练输入

在独立数据检查环境中安装已验证版本：

```bash
python -m pip install 'datasets==4.8.5'
```

```python
from datasets import load_dataset

data = load_dataset(
    "widebluesky/wbs-llm-instruct-demo", "instruct",
    revision="21213b40998690495308dac1dae09d669846579b",
)
print(data)
```

截至 2026-10-26，七份现用 demo Dataset 均公开，读取不需要登录。
私有或 gated 副本按权限使用已有登录，必要时传 `token=True`，不在代码中写入 Token。
此前加载验证直接使用 Hub 固定 SHA；主分支后续只更新文档时，不移动 `demo-v1`。

每份 Dataset 在 `source/` 保留原始文件；`data/` 为按 split 导出的 JSONL 视图。
需要使用现有项目训练器时，下载 Dataset snapshot，将任务配置的数据路径指向 `source/` 原文件：

- Embedding：`corpus.jsonl`、`queries.jsonl`、`qrels.jsonl`、`embedding_samples.json`。
- Ranker：`corpus.jsonl`、`queries.jsonl`、`qrels.jsonl`、`ranker_samples.json`、`candidates.json`。
- Decision：`triage.jsonl` 和 `tasks.json`。
- Base：`base.jsonl`。
- Instruct：`instruct.jsonl`。
- PPO：`ppo.jsonl`。
- GRPO：`grpo.jsonl`。

Embedding 有 4 个配置：`queries`、`corpus`、`qrels`、`embedding_training`（默认配置，train 24 条）。
Ranker 有 5 个配置：`queries`、`corpus`、`qrels`、`ranker_training`（默认配置，train 48 条）、`candidates`。
`queries` 保留 train 12 / validation 3 / test 3；`corpus` 有 12 篇文档，`qrels` 有 216 条判断。
训练样本配置只有 train，评估 split 在独立的 benchmark 配置中。
Decision 的 `triage` 保留独立 calibration split；Base/Instruct 为各自 train/validation/test。
PPO/GRPO 各只有一个默认配置，分别包含 train 4 / validation 2 / test 2；reference 仅用于奖励和评估。

## 自动 Parquet 视图

Hugging Face 在独立的 `refs/convert/parquet` 分支提供网页浏览和查询视图。
parquet-converter 的讨论是转换成功通知，不要求合并文件或更换训练格式。
项目训练器继续读取原始 `source/` 文件，上面的 `load_dataset` 示例继续固定 JSONL 数据版本。

七份现用 Dataset 均有转换分支。直接读取 Parquet 时，应另外固定转换分支解析后的提交，
明确 config/split，并逐字段、逐条、按顺序与训练版本核对。动态转换分支不能代替训练数据 SHA。
JSONL 与 Parquet 编码不同，文件哈希本来就不同；各自保留文件哈希，通过解码记录验证一致性。
未来大数据集可以另行验证并发布原生 Parquet；当前小型 demo 无需迁移。

卡片维护保留数据文件、原标签、训练指纹和模型权重，历史 manifest 和发布凭据不改写。
后续数据卡应注明访问状态检查日期、按需认证、固定训练提交，并区分 Hub 视图与训练源数据。
参考 [Hugging Face Parquet 文档](https://huggingface.co/docs/dataset-viewer/parquet)。

## 验证范围

- 2026-10-26：匿名读取七份公开 Dataset 的 14 个配置、34 个 split，JSONL 与 Parquet 的记录、字段及顺序完全一致；转换提交和训练提交分别记录。

- 数据格式、唯一 ID、分组和重复内容跨 split 检查、引用及正负标签规则。
- 数据指纹与产生已发布模型权重的训练记录匹配。
- 当前 7 份 Dataset 共 14 个配置。PPO/GRPO 新发布的 2 份、2 个配置在本地和 Hub 均逐条重载通过，默认配置也验证通过；原有 5 份沿用已验证的固定版本。
- 每份拆分包仅包含本任务训练样本，并能独立通过项目数据校验与标准 `load_dataset` 加载。
- 原始文件字节及发布文件 SHA256 一致。
- 模型卡的 Dataset 元数据、固定数据版本与 README 清单一致；其余模型文件哈希保持一致。

数据均为英文合成 smoke fixtures，验证工程链路与来源一致性，不构成业务质量或泛化效果评估。

完整来源与配置指纹保存在各 Dataset 的 `dataset_manifest.json`；数据卡源文件位于 [dataset-cards](dataset-cards/)。
后续发布真实模型前，应先验证并发布相应 Dataset，再在模型卡中关联 Dataset ID 和固定提交。
本目录的 demo 卡片仅适用于这些已验证数据与权重，不应直接复用到使用其他语料训练的版本。

## 共享检索 Dataset 的迁移

原 `widebluesky/wbs-retrieval-demo` 是历史组合数据集，记录的 `demo-v1` 提交为
`c75ca4e872c63c4683b266a4924a493968a1111f`。2026-10-26 当前凭据下 Hub 返回 HTTP 404，
无法区分仓库被删除或访问受限，也无法重新核验原标签与文件。当前 Embedding/Ranker
模型主分支仅关联各自的 Dataset；七份现用 Dataset/模型的原标签保持不变，后续可独立演进。
本次迁移仅拆分 Dataset 包和更新模型卡关联，已发布模型权重保持一致。

PPO/GRPO 最初以私有 `demo-v1` 发布，历史检查包含 Hub 下载后的文件哈希、推理输出和测试报告。
截至 2026-10-26 这两组模型/Dataset 均公开；历史记录中的私有状态描述当时发布，予以保留。
固定模型/数据 SHA 及验证记录见 [RL demo 发布记录](releases/20261008-rl-demo-v1.json)。
两份模型的测试 exact match 和 mean reward 均为 0.0，仅用于验证完整工程链路。
