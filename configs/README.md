# Configs

Store versioned YAML experiment configurations here. Keep credentials, machine-specific overrides and generated state outside Git.

Each task has an offline `smoke.yaml`. Larger model presets are templates: replace the data/output paths, inspect memory requirements and validate before training.

- [Diffusion](diffusion/README.md): full/LoRA and Stable Diffusion.
- [STT](stt/README.md): native Whisper transcription and WER/CER.
- [VAD](vad/README.md): Silero decoder fine-tuning and validation-only interval calibration.
- [TTS](tts/README.md): Qwen3-TTS Base single-speaker training; separate speech environment.
- [VLM](vlm/README.md): native LLaVA full/LoRA; fixed 7B Hub revision template.
- [VLA](vla/README.md): CLIP continuous-action head; frozen/full encoder updates.
- [VM / World Model](vm/README.md): state dynamics and fine-tuning a previous export.
- [JEPA](jepa/README.md): V-JEPA 2 / 2.1 supervised video probes and encoder adaptation.
