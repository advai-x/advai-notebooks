# Synthetic JEPA clip fixtures

Twelve clips contain a colored square moving left or right over four RGB frames,
at 0.0, 0.1, 0.2 and 0.3 seconds. Splits are 8 train / 2 validation / 2 test,
balanced across the two classes. Each clip is its own original source group.
Background variation keeps clips distinct; this is not natural-video training data
or a useful action-recognition benchmark.

`clips.jsonl` carries classification labels. `pretrain.jsonl` contains the same
clips/splits without labels for [V-JEPA 2 self-supervised training](../../../docs/jepa-pretrain.md).
SSL train excludes the recordings reserved for the downstream validation/test sets.

`python scripts/prepare_jepa_fixtures.py` reproduces the ASCII PPMs and JSONL,
refusing to overwrite different content. Only these named small fixtures are
allowlisted in Git. Real videos, labels, weights and caches remain ignored.
See the [media contract](../../../docs/jepa.md#clip-and-class-contract).
