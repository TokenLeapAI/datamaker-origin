# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. `documents` and `output_dir` are required; other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Image-caption / text pair JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `keep_ratio` | float | Fraction of pairs to keep after ranking by `align_score` (`k = max(1, int(n * keep_ratio))`) |
