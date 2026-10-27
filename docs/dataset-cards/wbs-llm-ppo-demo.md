---
language:
- en
task_categories:
- text-generation
size_categories:
- n<1K
tags:
- advai-notebooks
- ppo
- reinforcement-learning
- synthetic
- demo
configs:
- config_name: ppo
  default: true
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
  - split: test
    path: data/test.jsonl
---

# widebluesky/wbs-llm-ppo-demo

Independent synthetic prompt/reference dataset used to train the PPO demo model.
This repository contains only this task's data and can be loaded independently.

## Contents and split policy

Eight English fixtures: train 4, validation 2, test 2. Fields are `id`, `group_id`,
`split`, `messages` (role/content pairs ending in a user turn), and `reference`.
The reference is used to compute reward and evaluation; it is never appended to policy inputs.
Group IDs and prompt content are disjoint across splits. The two RL demo datasets
have the same question/answer content, with separate task IDs and versioned repositories.
These small splits are engineering fixtures, not a meaningful generalization benchmark.

`source/ppo.jsonl` preserves the training input byte for byte. `data/` contains split
views. `dataset_manifest.json` records source hashes, row fingerprints, the training
run, reward configuration, and initial SFT model provenance.

## Loading

```python
from datasets import load_dataset

data = load_dataset(
    "widebluesky/wbs-llm-ppo-demo", "ppo",
    revision="5b621b1b02f8f097a2036c0aa0f915e4df5b8e31",
)
```

As of 2026-10-26, this Dataset is public and can be read without a Hugging Face login.
For private or gated copies, use your existing login (`token=True` if needed); never
embed credentials in code. Access policy can change independently of data revisions.
Recorded validation uses Datasets 4.8.5.
For this project's training CLI, download the dataset snapshot and set
`data.samples` to `source/ppo.jsonl`.

## Versions and automatic Parquet view

Training examples above pin the original `demo-v1` data commit `5b621b1b02f8f097a2036c0aa0f915e4df5b8e31`.
Documentation on `main` may evolve without changing that tag, source files, splits,
training fingerprints or corresponding model weights.

Hugging Face automatically maintains a [Parquet browsing/query view](https://huggingface.co/datasets/widebluesky/wbs-llm-ppo-demo/tree/refs%2Fconvert%2Fparquet)
on `refs/convert/parquet`. Its converter discussion is a success notification;
no merge, format migration or retraining is required. Keep using the pinned JSONL
Dataset configurations, or `source/` files for project-native training.

The conversion ref is maintained by the Hub and can change. If reading its Parquet
files directly, pin that ref's resolved commit separately and verify the config,
split and record contents against the training revision. JSONL and Parquet file
hashes differ by encoding; compare decoded records rather than expecting equal bytes.
See the [official Parquet documentation](https://huggingface.co/docs/dataset-viewer/parquet).

## Training association and limitations

Used by [widebluesky/wbs-llm-ppo-demo](https://huggingface.co/widebluesky/wbs-llm-ppo-demo) in training run `20261007-6dfcf34d`.
The initial policy is the tiny SFT demo, not a pretrained production language model.
Training uses rule-based exact-match, token-overlap and length rewards.
The selected model's held-out exact match and mean reward are both 0.0.
Data are synthetic, contain no real user conversations, and support lifecycle verification
only. No claim of production readiness, quality improvement, or representative coverage.
