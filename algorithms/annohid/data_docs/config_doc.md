# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Medical-post JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | NER / review / MCN temperature (default / smoke YAML `0.0`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `random_seed` | int | Loaded from YAML (default `7`); unused by the current runner |
