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
