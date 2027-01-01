# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `k` | int | Similarity neighbors kept per document (default / smoke YAML `3`) |
| `batch_size` | int | Documents per dependency batch (default / smoke YAML `6`) |
| `n_chunks` | int | Maximum chunks sampled per document when scoring a pair (default / smoke YAML `2`). On the smoke fixture each document yields only one 16-token prefix |
| `chunk_size` | int | Tokens per sampled chunk (default / smoke YAML `16`) |
| `context_tokens` | int | Packed-context token budget (default / smoke YAML `80`) |
| `seed` | int | RNG seed for the greedy start document (default / smoke YAML `42`) |

This package has no model, temperature, or API settings.
