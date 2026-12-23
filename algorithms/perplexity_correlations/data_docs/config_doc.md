# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. Output files are written under a fresh `output_dir/run-<timestamp>/` at run time.

`documents`, `model_matrix`, `benchmarks`, and `output_dir` are required. Other keys fall back to `lib/config.py` defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Domain-labeled page JSONL |
| `model_matrix` | path | JSON with `domains`, `models`, and `bpb` |
| `benchmarks` | path | JSON with `models` and `error` |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log basename placed in the run dir (default `run.log`) |
| `token_budget` | int | Max tokens to keep (YAML `120`; code default `200`) |
| `seed` | int | Loaded (default `42`); current `run.py` does not use it |
