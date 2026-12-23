# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Labeled JSONL (`id`, `text`, `label`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `k` | int | k-NN neighborhood size (default `2`) |
| `keep_ratio` | float | Per observed-label keep fraction; each class keeps `max(1, int(n * keep_ratio))` (default `0.75`) |
| `seed` | int | Loaded by the config (default `42`); unused by `run.py` |
