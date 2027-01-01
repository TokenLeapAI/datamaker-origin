# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`docs` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `docs` | path | Document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.0`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `256`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_weights` | int | Dirichlet weight vectors used as proxy runs (default / smoke YAML `8`) |
| `search_samples` | int | Candidate weight vectors in the optimal-weight search (default / smoke YAML `200`) |
| `keep_ratio` | float | Fraction of documents kept per subset (default / smoke YAML `0.5`) |
| `seed` | int | RNG seed for Dirichlet sampling (default / smoke YAML `42`) |

The keep count is `max(1, ceil(n_docs * keep_ratio))`.
