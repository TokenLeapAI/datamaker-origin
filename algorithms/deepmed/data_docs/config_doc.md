# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `pages`, `existing_qa`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed entity JSONL |
| `pages` | path | Cached page JSONL |
| `existing_qa` | path | Existing medical QA JSONL for hard-subset curation |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.4`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `1024`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_chains` | int | Seed entities expanded into chains (default / smoke YAML `2`) |
| `hop_length` | int | Entities per chain (default / smoke YAML `3`) |
| `n_trials` | int | pass@k and hard-filter trials (default / smoke YAML `2`; paper pass@4) |
| `seed` | int | RNG seed (default / smoke YAML `7`) |
