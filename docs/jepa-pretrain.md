# V-JEPA 2 self-supervised pretraining

English | [简体中文](jepa-pretrain.zh-CN.md)

Train a native V-JEPA 2 encoder and predictor on **unlabeled local video clips**,
using an exponential-moving-average (EMA) teacher. Start from a random small
architecture or continue learning from a complete native pretrained checkpoint.
Export the encoder into the existing [probe and supervised fine-tuning](jepa.md)
workflow. This track provides a bounded teaching/experimentation recipe, not a
reproduction of Meta's large-scale data mixture, schedule or benchmark results.

Run the paired [English](../notebooks/jepa/03_pretrain.ipynb) /
[Chinese](../notebooks/jepa/03_pretrain.zh-CN.ipynb) tutorial first. It exercises
scratch training, interruption/recovery, domain initialization and a real downstream
probe with synthetic clips. The continuation example reuses synthetic data to
validate mechanics; demonstrating adaptation requires a separate domain corpus.

## Install and start

```bash
python -m pip install -e '.[jepa,notebooks,dev]'
python -m advai_notebooks.jepa.pretrain validate --config configs/jepa/pretrain/smoke.yaml
python -m advai_notebooks.jepa.pretrain run --config configs/jepa/pretrain/smoke.yaml
python -m advai_notebooks.jepa.pretrain run --config configs/jepa/pretrain/continue_smoke.yaml
```

The CLI alias is `advai-jepa-pretrain`; a module invocation also works without
refreshing an existing editable installation. The extra remains `jepa`, with
Transformers 5.18.0. Use a separate environment from the incompatible STT/TTS extras.
Training never uploads models, data or diagnostics.

| Preset | Purpose |
| --- | --- |
| `smoke.yaml` | Random native tiny student/predictor, copied teacher; CPU fp32 |
| `continue_smoke.yaml` | New experiment initialized from the smoke SSL bundle |
| `scratch_small.yaml` | Configurable small native architecture, CUDA bf16 template |
| `domain_vjepa2.yaml` | Pinned official V-JEPA 2 ViT-L, CUDA bf16 domain template |

Copy real templates to ignored `configs/local/`, change media/output paths and
run with `--root .`. Measure your GPU's actual memory use before a long run.
`max_weight_memory_gb` checks only fp32 student + predictor + EMA teacher weights;
optimizer, gradients, activations and CPU export staging require additional memory.
Single-device fp32 and CUDA bf16 are supported. fp16, DDP/FSDP, image/video mixtures,
V-JEPA 2.1 dense/deep supervision and robot action conditioning are outside this recipe.
BF16 keeps master parameters/EMA in fp32 and uses no loss scaler.

## Objective and information boundary

```mermaid
flowchart LR
    V[Same augmented video] --> P[Nonoverlapping patch embeddings]
    P --> C[Keep visible token indices]
    C --> S[Student transformer]
    S --> R[Native predictor + target positions]
    V --> T[EMA teacher: complete video, no gradients]
    T --> H[Normalize and select target features]
    R --> L[Masked latent L1 loss]
    H --> L
    L --> O[Update student and predictor]
    O --> E[EMA update teacher]
```

The teacher receives the full transformed clip. The student receives only visible
patch embeddings, with original spatiotemporal indices for native RoPE. Prediction
targets are teacher features at hidden positions, normalized across feature channels.
The loss is mean absolute feature error over the selected target tokens/channels.
No class label, pixel reconstruction target, text prompt or negative pair is used.

**Do not call the ordinary HF model forward with masks as an SSL training shortcut.**
In the pinned version it first runs the complete encoder, then gathers predictor
context. This adapter removes hidden tokens **before the first student attention
layer** and calls the existing native transformer blocks/predictor. Tests change
hidden patch pixels and require unchanged student predictions, while the teacher's
full-video representation changes. The network components and native weight layout
remain Transformers V-JEPA 2; the SSL assembly is project-owned.

This first recipe uses one mask family and the native predictor's default mask-token
slot. It does not reproduce the official multi-family/multi-clip schedule. The
predictor's token bank remains one native parameter; unused slots can receive
optimizer weight decay even when they receive zero data gradient.

## Unlabeled clip contract and augmentation

Use a separate JSONL file without `label` or other supervision fields:

```json
{"id":"clip-1","group_id":"recording-1","split":"train","frames":["frames/0.png","frames/1.png","frames/2.png","frames/3.png"],"timestamps":[0.0,0.1,0.2,0.3]}
```

Bounded local videos use the same `video`, `start_seconds`, `end_seconds` fields
as [supervised clips](jepa.md#clip-and-class-contract). Train, validation and test
must be nonempty. IDs, recording groups, identical decoded clips, reused source
frames and overlapping intervals cannot cross splits. Split by recording/session
before clipping; recompressed/semantic duplicates still require dataset curation.
Paths remain relative to the JSONL directory, with the existing path, pixel, time
and decode limits. Validation/test videos do not update the teacher or student.

`data.candidate_frames` uniformly samples an ordered candidate sequence across
the declared clip. Training chooses a random contiguous `model.num_frames` window
within that sequence. Set more candidate frames to vary temporal windows; the tiny
four-frame fixtures have only one possible window. This is not fixed-FPS resampling.

One random resized crop and one horizontal-flip decision are applied consistently
to **all frames of a training clip** and shared by student/teacher. Validation/test
use a center temporal window and saved shortest-edge/center-crop preprocessing.
RGB conversion, PIL bilinear resize and ImageNet normalization are explicit.

Block masks are sampled on the tubelet/patch grid using spatial area, temporal
extent, aspect ratio and block count. Hidden block unions are excluded from the
student. For a batch, context and target lists are independently truncated to their
shortest lengths, with no token padding; trimmed targets are never revealed to the
student. Empty/full masks fail after bounded retries. Evaluation uses fixed local
generators derived from split, clip IDs and `evaluation.mask_seed`, independent of
the training RNG. Keep evaluation batching/settings fixed when comparing diagnostics.

## Scratch training and domain continuation

`model.initialization: scratch` constructs a native architecture from the width,
depth, head, patch and predictor fields; `id`/`revision` must be absent. The teacher
starts as an exact copy of the student encoder. The default architecture is small
and random. The small CUDA preset is an educational configuration, not an official
pretrained model or a measured quality result.

`model.initialization: pretrained` supports two explicit sources:

- A **complete SSL bundle** (`pretrain_export/`): preserves student encoder,
  predictor and teacher separately. Use this for a new domain/data/schedule while
  keeping all three trained networks. Crop size and temporal length must match.
- A **native VJEPA2Model directory or pinned Hub repository**: loads its encoder
  and predictor and copies that encoder into a new teacher. Missing/unexpected
  network tensors fail; no silent random predictor fallback is allowed. A native
  inference export is initialization, not recovery of an old optimizer.

The real preset pins `facebook/vjepa2-vitl-fpc64-256` at
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`. It uses 16 frames and a declared simplified
mask/augmentation recipe; these are not the paper's original training settings.
Changing architecture fields affects scratch initialization; native sources retain
their own architecture. Do not infer trained quality from a successful load.

## Optimizer, schedules and recovery

The student and predictor train; teacher parameters are gradient-free and stay in
eval mode. Gradient accumulation weights each microbatch by its actual number of
predicted tokens, including incomplete final batches/windows. Gradients must be
finite before clipping and the optimizer update. EMA advances **once per successful
optimizer update**, using the newly updated student encoder. Failed steps do not
advance EMA or the schedule position.

Learning rate uses optional linear warmup followed by cosine decay to
`min_lr_ratio`; EMA momentum interpolates from `ema_start` to `ema_end`. Both use
the completed optimizer-step counter, not microbatch count. Gradient checkpointing
uses non-reentrant native block/predictor recomputation.

```bash
python -m advai_notebooks.jepa.pretrain run \
  --config configs/jepa/pretrain/smoke.yaml \
  --resume outputs/jepa/pretrain/smoke/latest
```

Atomic completed-epoch checkpoints include student/predictor, teacher, optimizer,
global step, history and Python/NumPy/Torch/device RNG. Boundary zero also supports
replaying an interrupted first epoch. A partial epoch replays from the last complete
boundary. Configuration, media fingerprints, dependency versions, device and source
must match. Changing the total epoch budget is a new experiment, not resume.
CPU tests compare interrupted/uninterrupted weights and histories, including random
augmentation, masks, stochastic depth and gradient checkpointing. CUDA/BF16 recovery
requires target-hardware validation and is not guaranteed bitwise across devices.

## Diagnostics, export and downstream assessment

Validation/test report target-token-weighted `latent_l1`, clip/target counts,
teacher token-feature standard deviation and pooled-clip feature standard deviation.
These are drift/collapse diagnostics. A loss reduction alone does not establish
better representations, and variance alone cannot rule out every collapse mode.
The teacher and its targets evolve, so raw SSL losses across epochs/runs do not
share a stationary target. The default export is the **final fixed-budget EMA
encoder**, not the checkpoint with minimum moving-target loss. Test is report-only.

```bash
python -m advai_notebooks.jepa.pretrain evaluate \
  --config configs/jepa/pretrain/smoke.yaml \
  --checkpoint outputs/jepa/pretrain/smoke/pretrain_export \
  --split test --output outputs/jepa/pretrain/test.json
python -m advai_notebooks.jepa.pretrain export \
  --checkpoint outputs/jepa/pretrain/smoke/pretrain_export \
  --encoder teacher --output outputs/jepa/pretrain/teacher-native
```

`pretrain_export/` is a complete three-network bundle for new SSL experiments.
`encoder_export` in the run report points at a native HF directory under
`exports/epoch-N/`, including the EMA encoder, trained student predictor,
preprocessing and source metadata. The predictor is retained for native compatibility;
encoder selection is explicit (`teacher` by default, or `student`). Neither inference
exports nor bundles contain optimizer recovery state, videos or datasets.

For a downstream task, set the existing probe's `model.id` to `encoder_export`,
match `num_frames`/`crop_size`, configure classes and labeled clips, and use a new
output/cache directory. Then fine-tune the complete probe export with
`training.mode: last_blocks` or `full`. Keep downstream test recordings out of the
SSL training corpus. Compare frozen probes under the same label budget, splits,
head and training budget; report multiple seeds on real data before claiming gains.

## Verification boundary and references

Native tiny CPU tests cover hidden-pixel independence, real gradients, EMA ordering,
failed-step handling, schedules, exact epoch recovery, strict source loading, media
guards, CLI and actual SSL → native encoder → probe → fine-tune handoffs. The paired
notebook saves its synthetic diagnostic plots. Real pretrained GPU fine-tuning,
BF16 memory/quality and free-Colab fit still require separate measurements.

References: [official V-JEPA 2 training](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa/train.py),
[official block masking](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/src/masks/multiseq_multiblock3d.py),
[pinned Transformers components](https://github.com/huggingface/transformers/blob/v5.18.0/src/transformers/models/vjepa2/modeling_vjepa2.py).
We use these components through the installed library and implement our own bounded
masking/training assembly. Check upstream checkpoint and data licenses separately.
