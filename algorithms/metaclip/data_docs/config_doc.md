# Config keys (`quick.yaml`)

Keys present in `io_data/config/quick.yaml`. Paths resolve relative to the config file unless absolute. `pairs`, `metadata`, and `output_dir` are required by `load_config`; the remaining keys have code defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `pairs` | path | Image-text pair JSONL |
| `metadata` | path | Metadata concept JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (written inside the run dir) |
| `t` | int | Per-concept keep cap used in independent sampling |
| `seed` | int | RNG seed for sampling |
