# JEPA tests

Install `.[jepa,dev,publish]`, then run `python -m pytest tests/jepa -q`.
Native small V-JEPA 2 / 2.1 tests cover actual gradients/update scopes, feature
caches, clip-weighted metrics, real lossless PyAV decoding, media/label guards,
exact epoch recovery, classifier/encoder handoffs, strict tensor loading and
offline publication. No dense stand-in substitutes for a video backend.

`python scripts/verify_jepa_vendor.py` independently compares the 2.1 sources to
their recorded upstream commit. Official `.pt` loader mechanics are tested with
small native tensors; real pretrained GPU fine-tuning, free-Colab fit and domain
quality require separate target-hardware validation.

`test_pretrain.py` additionally exercises native V-JEPA 2 SSL: hidden-pixel
independence before student attention, encoder/predictor gradients, teacher EMA,
failed-step handling, fixed evaluation masks, schedules, exact epoch recovery,
unlabeled media contracts and actual SSL → probe → fine-tuning. CUDA bf16 remains
a target-hardware check; the default suite runs on CPU.
