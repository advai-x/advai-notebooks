# Scripts

Command-line entry points for repeatable data preparation, training, evaluation and export jobs.

`validate_notebooks.py` uses nbformat/nbclient to validate notebooks, optionally execute
them top-to-bottom and save outputs, and render HTML previews with nbconvert.

```bash
python scripts/validate_notebooks.py notebooks/vlm/01_finetune.ipynb
python scripts/validate_notebooks.py notebooks/vlm/01_finetune.ipynb \
  --execute --kernel python3 --html-dir outputs/notebook-previews
```

The chosen kernel must have the relevant task extras installed. Executing a tutorial
creates a fresh experiment under ignored `outputs/`; it does not upload anything.

`prepare_speech_fixtures.py` deterministically recreates the small checked-in sine-wave
WAV fixtures; it refuses to overwrite different audio. These tones are not real speech.
`build_speech_notebooks.py` scaffolds paired English/Chinese speech tutorials with
nbformat. Existing notebooks require explicit `--replace`, which clears saved outputs;
rerun `validate_notebooks.py --execute` after regenerating.

`prepare_vad_fixtures.py` recreates eight named synthetic tone/noise clips without
overwriting different audio. `build_vad_notebooks.py` creates the paired fine-tuning
and offline detection/segmentation tutorials; `--replace` clears saved outputs.

`build_moe_notebooks.py` creates paired Base CPT / Instruct SFT native MoE tutorials,
including router diagnostics, expert LoRA, epoch recovery and native merge checks.
It refuses existing notebooks unless `--replace` is explicit; re-execute both languages
with `validate_notebooks.py` after regeneration.

`prepare_jepa_fixtures.py` recreates the small synthetic RGB clips and their labels;
it refuses to overwrite different media. `build_jepa_notebooks.py` creates paired
English/Chinese probe and encoder fine-tuning tutorials; `--replace` clears outputs.
`verify_jepa_vendor.py` compares the vendored V-JEPA 2.1 encoder with the fixed
upstream commit after the documented import rewrites. Verification needs network
access; training uses the local source without fetching remote Python.

`build_jepa_pretrain_notebooks.py` scaffolds the paired V-JEPA 2 SSL tutorials,
including hidden-pixel isolation, epoch recovery, domain initialization, diagnostics
and an actual EMA-encoder-to-probe handoff. `--replace` clears saved outputs; execute
both languages with `validate_notebooks.py` after regenerating.
