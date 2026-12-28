# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`posts` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `posts` | path | Stack Exchange-style post JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.3`) |
| `max_tokens` | int | Max generation tokens (loader default `1024`; smoke YAML `2048` so graph JSON can parse) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `vote_percentile` | float | Percentile of top-answer votes used as the keep threshold (default / smoke YAML / paper `90`) |
| `min_answer_sentences` | int | Minimum sentences in the top answer (default / smoke YAML / paper `6`) |
| `stop_prob` | float | Geometric stop probability before each follow-up (default / smoke YAML / paper `0.2`) |
| `max_followups` | int | Hard cap on follow-up exchanges (default / smoke YAML `3`) |
| `seed` | int | RNG seed for geometric stops (default / smoke YAML `42`) |
