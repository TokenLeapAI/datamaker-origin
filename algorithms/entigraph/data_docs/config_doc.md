# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Source document JSONL (`id`, `text`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Relation-stage chat temperature (default `0.4`). Entity stage is hardcoded to `0.2`. |
| `max_tokens` | int | Relation-stage max generation tokens (default `256`). Entity stage is hardcoded to `128`. |
| `reasoning` | string | Loaded (default `none`); the local `chat()` helper does not forward it to the API |
