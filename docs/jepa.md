# JEPA — V-JEPA 2 / 2.1 probes and supervised fine-tuning

English | [简体中文](jepa.zh-CN.md)

This independent track adapts native V-JEPA video encoders to **single-label clip
classification**. It includes frozen linear/attentive probes, last-block and full
video-encoder adaptation, deterministic feature extraction, epoch recovery and
inference exports. For the separate V-JEPA 2 masked-latent objective, follow the
[self-supervised pretraining guide](jepa-pretrain.md) and
[pretraining notebook](../notebooks/jepa/03_pretrain.ipynb). The supervised commands
on this page do not perform self-supervised pretraining. Action-conditioned world
modeling, video generation and robot planning remain outside these workflows.

Start with [the probe notebook](../notebooks/jepa/01_probe.ipynb), then
[the fine-tuning notebook](../notebooks/jepa/02_finetune.ipynb). Both have Chinese
companions and exercise both native backends with offline synthetic inputs.

## Install and run

```bash
python -m pip install -e '.[jepa,notebooks,dev,publish]'
python -m advai_notebooks.jepa validate --config configs/jepa/smoke.yaml
python -m advai_notebooks.jepa run --config configs/jepa/smoke.yaml
python -m advai_notebooks.jepa run --config configs/jepa/smoke_vjepa21.yaml
```

The CLI alias is `advai-jepa`. Use a fresh environment rather than mixing this
Transformers 5.18.0 task with the incompatible TTS/STT environment. The native 2.1
encoder also uses PyTorch, timm and einops; PyAV decodes local video without the
upstream `decord` dependency. The initial implementation is single-process,
single-device **fp32**; AMP, distributed training and LoRA are not provided.

| Configuration | Source | Update policy |
| --- | --- | --- |
| `smoke.yaml` | Random native tiny V-JEPA 2 | Frozen linear probe with a feature cache |
| `smoke_finetune.yaml` / `smoke_full.yaml` | Same tiny family | Last block / full video encoder |
| `smoke_vjepa21.yaml` | Random native tiny V-JEPA 2.1 | Frozen linear probe with a feature cache |
| `smoke_vjepa21_finetune.yaml` / `smoke_vjepa21_full.yaml` | Same tiny family | Last block / full video encoder |
| `vjepa2_probe.yaml` / `vjepa2_finetune.yaml` / `vjepa2_full.yaml` | Pinned official HF V-JEPA 2 ViT-L | Real-model templates |
| `vjepa21_probe.yaml` / `vjepa21_finetune.yaml` / `vjepa21_full.yaml` | Explicit local official 2.1 distilled ViT-B checkpoint | Real-model templates; fill its SHA256 |

Set `model.head: attentive` to use the alternative probe. Our attentive head is a
small learned-query cross-attention classifier, **not the exact multi-layer probe
or benchmark protocol from the paper**. The linear probe uses mean final-layer
tokens followed by trainable LayerNorm and a linear classifier. Neither receives
a pretrained classification head when initialized from a bare encoder.

## Native backend boundaries

`backend: vjepa2` uses Transformers' native `VJEPA2Model.get_vision_features`.
The predictor is never used or trained by this supervised objective; it is retained
in native V-JEPA 2 packages for reload interoperability. Tiny uses a real small
V-JEPA 2, not a dense image encoder substituted for a video architecture.

`backend: vjepa2_1` uses the official 2.1 encoder mechanics vendored at commit
`204698b45b3712590f06245fbfba32d3be539812`. Only import paths and the deprecated
timm import alias are changed. Source attribution and the upstream MIT license live
in `src/advai_notebooks/jepa/_vendor/`. No floating `torch.hub.load`, remote Python
execution, original predictor, training application or upstream downloader is used.
Run `python scripts/verify_jepa_vendor.py` to compare the files with that exact commit.

The 2.1 tiny model retains the native 12-block encoder, separate image/video patch
embeddings, modality embeddings, corrected/interpolated RoPE and native normalization,
at reduced width. The real first-release adapter targets the **distilled ViT-B**,
not every giant/large checkpoint. Small distilled weights do not imply that the
original teacher/distillation training recipe fits a small GPU.

For real 2.1, explicitly download the [official ViT-B checkpoint](https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt)
outside Git, compute `shasum -a 256 path/to/checkpoint.pt`, and set
`model.id` and `model.checkpoint_sha256` in a copied preset. Loading verifies the
hash, uses `torch.load(weights_only=True, mmap=True)` and strictly matches native
`ema_encoder` tensors after documented key-prefix cleanup. Missing/unexpected keys
fail; there is no partial random fallback. The original checkpoint is about 1.66 GB
on disk and includes more than the encoder; exported classifiers omit those unused
training tensors.

## Clip and class contract

Each JSONL line is one labeled clip. Use either ordered local RGB frames:

```json
{"id":"clip-1","group_id":"recording-1","split":"train","frames":["frames/0.png","frames/1.png","frames/2.png","frames/3.png"],"timestamps":[0.0,0.1,0.2,0.3],"label":"left"}
```

or a bounded interval in a local video:

```json
{"id":"clip-2","group_id":"recording-2","split":"train","video":"videos/example.mp4","start_seconds":1.0,"end_seconds":3.0,"label":"right"}
```

- Paths are relative to the JSONL directory; missing, absolute, parent-traversing
  and escaping symlink paths fail. Frame lists need aligned, finite, strictly
  increasing timestamps and consistent dimensions. Videos use presentation timestamps.
- Set `model.classes` in the exact intended output order. All configured classes
  must appear in training; unknown labels fail. Train/validation/test must be nonempty.
- Group by original recording/session/subject before generating clips. Groups,
  reused source-frame files, overlapping intervals of the same video, and identical
  decoded full or sampled clips cannot cross splits. Semantically similar videos,
  recompressed copies and mislabeled group provenance still require your review.
- `model.num_frames` frames are sampled by rounded uniform indices including both
  endpoints, not by assumed FPS. Selected timestamps are returned. This preserves
  order but does not resample variable-FPS data to a fixed control frequency.
- Too-short clips are rejected rather than repeated or padded. Decode frame count,
  frame pixels and clip duration are bounded by `data.max_decode_frames`,
  `max_frame_pixels` and `max_clip_seconds`. Validation streams video frames rather
  than storing the whole decoded interval. Training re-decodes selected frames lazily.

The deterministic preprocessing is RGB → PIL bilinear shortest-edge resize → center
crop → ImageNet normalization. V-JEPA 2 reads its pinned processor resize policy;
the 2.1 preset explicitly uses a 438-pixel shortest edge and 384-pixel crop. There
are no random spatial augmentations or multi-view evaluation. This is a declared
adaptation recipe, not a reproduction of all official evaluation transforms.
The real presets sample 16 frames instead of the original 64-frame setup; they
must not be presented as reproducing published benchmark numbers.

## Probe, last blocks and full training

`training.mode` makes parameter updates explicit:

- `probe`: encoder parameters are frozen and the encoder stays in eval mode even
  while the head trains. Both linear and attentive heads are supported.
- `last_blocks`: only the last `training.last_blocks` transformer blocks and final
  output normalization train, alongside the head. Earlier blocks remain frozen/eval.
- `full`: all video-used encoder parameters and the head train. The unused V-JEPA 2
  predictor, and unused 2.1 image-only/SSL readout parameters, remain frozen.

`gradient_checkpointing: true` is available for encoder adaptation. Validation
selects by clip-weighted NLL, including the epoch-zero baseline. Test is report-only.
Accuracy and macro F1 are supplementary metrics; macro F1 covers all configured
classes and assigns zero when a class has no true or predicted support. Confusion
matrix rows are gold classes, columns are predictions. NLL is supervised cross
entropy, **not** a JEPA masked-prediction loss or proof of world-modeling ability.
Reports and exports include actual total/trainable encoder/head parameter counts.

### Frozen feature caches

`data.cache_features: true` is valid only for `probe`. Caches are keyed by encoder
weight bytes, sampled clip pixels, preprocessing, temporal length, representation,
source code and relevant package versions. Changed weights/data/settings create new
keys; incompatible provenance or malformed tensors fail instead of silently training.

Linear probes cache a mean-pooled vector per clip; attentive probes cache token
sequences, which can use much more disk space. Caches live under ignored `outputs/`
by default and never belong in inference/publication packages. A cache is a derived
training artifact and can expose private visual information; protect it like data.

## Fine-tune an existing probe and recover an interrupted run

To preserve an existing classifier, set `model.id` to a complete JEPA export and
keep backend, class order, head and clip semantics unchanged. A new training mode
then updates the saved encoder/head rather than randomly replacing either one.
To change classes or create a new head, point explicitly at the export's `encoder/`
directory and configure the new task. Use a **new output directory** in both cases.

```bash
python -m advai_notebooks.jepa run --config configs/jepa/smoke_finetune.yaml
python -m advai_notebooks.jepa run --config configs/jepa/smoke_finetune.yaml \
  --resume outputs/jepa/smoke_finetune/latest
python -m advai_notebooks.jepa evaluate --config configs/jepa/smoke_finetune.yaml \
  --checkpoint outputs/jepa/smoke_finetune/export --output outputs/jepa/test.json
```

`latest` points to an atomic completed-epoch checkpoint with native model/head,
optimizer and RNG state. Configuration, data/media, relevant source and dependency
versions must remain unchanged. A partial epoch replays from the previous complete
boundary. Inference exports cannot resume optimizer state. CPU tests check matching
interrupted/uninterrupted weights; CUDA/MPS recovery requires hardware validation.

## Extract, predict, export and publish

```python
from advai_notebooks.jepa.model import JEPAModel

model = JEPAModel.load("outputs/jepa/smoke/export")
clip = {"root": "data/sample/jepa", "frames": [f"frames/clip-11-{i}.ppm" for i in range(4)],
        "timestamps": [0.0, 0.1, 0.2, 0.3]}
features = model.extract(clip)  # Mean embedding, token shape and selected timestamps
prediction = model.predict(clip)  # Label and ordered class probabilities
```

`extract` returns a mean final-layer video representation, not a text-aligned CLIP
embedding. `predict` probabilities are uncalibrated classifier outputs. The CLI's
`extract` / `predict` accept a JSON request list via `--input`, plus `--checkpoint`
and `--output`. `export` copies to a new/empty destination. Exports contain
`encoder/`, `head.safetensors` and `advai_metadata.json`, retaining class order,
preprocessing, sampling and source provenance. V-JEPA 2's encoder directory loads
with native Transformers; 2.1 reloads through our pinned native adapter, not a
mislabelled Transformers V-JEPA 2 config.

```bash
python -m advai_notebooks.jepa publish --export-dir outputs/jepa/smoke/export \
  --repo-id your-org/jepa-classifier --dry-run
```

Offline publication previews whitelist and reload inference assets. No clips,
timestamps/labels dataset, caches, optimizer state or logs are uploaded. Publication
defaults to private and requires removing `--dry-run` explicitly. Training and
notebooks do not upload anything. Keep upstream copyright notices and review each
checkpoint/data license; this repository's MIT license does not replace them.

## Validation scope

The default fixtures are 12 synthetic four-frame RGB clips, not natural video.
Native tiny tests check actual probe/encoder gradients, frozen/last/full update scope,
cache parity/invalidation, local-video decoding, label/media bounds, strict epoch
recovery, inference reload, native tensor loading and offline publication.
The 2.1 source comparison is independent of the reduced-width lifecycle checks.
Real pretrained GPU fine-tuning, free-Colab fit, AMP, target-domain accuracy and
planning success are **not established**. A lower synthetic NLL is not a quality claim.

Official sources: [V-JEPA 2/2.1 code and model links](https://github.com/facebookresearch/vjepa2),
[V-JEPA 2 Transformers](https://huggingface.co/docs/transformers/model_doc/vjepa2),
[V-JEPA 2.1 paper](https://arxiv.org/abs/2603.14482).
