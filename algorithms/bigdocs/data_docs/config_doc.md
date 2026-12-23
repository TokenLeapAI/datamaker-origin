# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. `documents` and `output_dir` are required; other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Candidate document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `allowed_licenses` | list[string] | License ids to keep (compared lowercased; default `mit`, `apache-2.0`, `cc-by-4.0`) |
