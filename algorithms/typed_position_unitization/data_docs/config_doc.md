# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`corpus` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `corpus` | path | Sentence JSONL with gold / mass / unlabeled splits |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.0`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `256`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `negative_keep` | int | Max empty gold sentences to keep (default / smoke YAML `1`) |
| `seed` | int | RNG seed for gold-span marker placement (default / smoke YAML `7`) |
