# Config keys (`quick.yaml`)

Keys present in `io_data/config/quick.yaml`. Paths resolve relative to the config file unless absolute. `seeds`, `test_bank`, and `output_dir` are required by `load_config`; the remaining keys have code defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed problem JSONL |
| `test_bank` | path | Test-bank JSONL used for decontamination |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (written inside the run dir) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `temperature` | float | Chat temperature for question augmentation |
| `max_tokens` | int | Max tokens for solve calls (question-aug is hard-coded to 128) |
| `reasoning` | string | Loaded from YAML; this package’s `chat()` does not send it to the API |
| `n_solutions` | int | Number of solutions sampled per augmented question |
