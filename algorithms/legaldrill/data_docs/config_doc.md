# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`items` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `items` | path | Legal Yes/No JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id used for every LLM role (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Audit / rejected / chosen temperature (default / smoke YAML `0.2`) |
| `student_temperature` | float | Exploration temperature (default / smoke YAML `0.4`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `1536`). Verification currently uses `256` and hardcoded temperature `0.0` |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `k` | int | Error instructions sampled per context (default / smoke YAML `2`) |
| `tau` | float | Keep a pair when Difficulty is **>** this (paper / default / smoke YAML `0.0`) |
| `snippet_top_k` | int | Snippets retrieved from a long `document` (default / smoke YAML `5`) |
