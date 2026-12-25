# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`corpus` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `corpus` | path | Raw text JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Loaded from YAML (default `0.2`); rewrite uses `temperatures` instead. Localize and toxicity scoring use `0.0`. |
| `max_tokens` | int | Max rewrite tokens (default `512`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `lambda_weight` | float | Fusion weight on non-toxicity (paper / default `0.5`). Similarity weight is `1 - lambda_weight`. |
| `temperatures` | float[] | Rewrite sampling temperatures (paper `{0.6, 0.8, 1.0, 1.2, 1.3, 1.5}`; default / smoke YAML `[0.6, 1.0, 1.5]`) |
