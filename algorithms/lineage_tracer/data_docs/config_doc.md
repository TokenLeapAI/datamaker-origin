# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`datasets`, `samples`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `datasets` | path | Dataset catalog JSONL |
| `samples` | path | Instruction JSONL keyed by `dataset_id` |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens (default `1024`) |
| `reasoning` | string | If truthy, sent as OpenRouter `reasoning.effort` (smoke YAML `none`) |
| `min_year` | int | Drop datasets whose `release_date` year is before this (paper / default `2020`) |
| `confidence_threshold` | float | Keep traced sources at or above this confidence (default `0.6`) |
| `min_chars` | int | Minimum concatenated instruction+input+output length (default `12`) |
| `max_chars` | int | Maximum concatenated length (default `800`) |
| `ngram` | int | Token n-gram size for near-dup Jaccard (paper / default `8`) |
| `jaccard_threshold` | float | Drop a sample if Jaccard vs a kept sample is ≥ this (paper / default `0.7`) |
| `max_depth` | int | Max recursive expansion depth for newly traced sources (default `3`) |
