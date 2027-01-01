# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`social_tags` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `social_tags` | path | Social tag JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.7`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_roots` | int | Generated root tags (default / smoke YAML `2`) |
| `max_depth` | int | If `≥ 2`, expand each root once (default / smoke YAML `2`) |
| `n_leaves` | int | Shuffled leaves kept for question synthesis (default / smoke YAML `2`) |
| `tasks` | list or comma string | Task names (default / smoke YAML `Daily Chat`, `Creation`) |
| `seed` | int | RNG seed for leaf shuffle (default / smoke YAML `42`) |

Known task descriptions live in `lib/parse.py`. Unknown task names fall back to the raw task string.
