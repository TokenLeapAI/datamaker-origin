# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | JSONL of `(context, target)` pairs |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens (default `16`) |
| `reasoning` | string | Loaded (default `none`); `common_lib.llm.chat` discards it |
| `drop_ratio` | float | Fraction of rows to truncate after ranking by `error_norm` (default `0.3`). Actual drop count is `max(1, int(n * drop_ratio))`. Sample YAML sets `0.34`. |
