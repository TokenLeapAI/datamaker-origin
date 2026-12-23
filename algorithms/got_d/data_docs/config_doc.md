# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`target`, `candidates`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `target` | path | Target-distribution JSONL (`id`, `text`) |
| `candidates` | path | Candidate-pool JSONL (`id`, `text`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `select_k` | int | Number of candidates to keep (default `2`; clamped to `[1, n_candidates]` when the pool is non-empty) |
