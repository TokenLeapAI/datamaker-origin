# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Formal-statement JSONL (`id`, `formal`, optional `deps`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Informalize / augment temperature (default `0.3`). NLI call is hardcoded to `0.0`. |
| `max_tokens` | int | Informalize / augment max tokens (default `256`). NLI call is hardcoded to `8`. |
| `reasoning` | string | Loaded (default `none`); the local `chat()` helper does not forward it to the API |
