# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`tables` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `tables` | path | Flat web-table JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Query / critic / CoT temperature (default / smoke YAML `0.0`). CoT sampling currently hardcodes `0.7` |
| `question_temperature` | float | Question-style temperature (default / smoke YAML `0.8`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`). Question calls cap this at `512` |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `queries_per_service` | int | Complexity tiers synthesized per service, taken from the front of the four-tier list (loader default `2`; smoke YAML `4`) |
| `question_styles` | int | Style candidates sampled per aligned query (default / smoke YAML `3`; max 9) |
| `cot_samples` | int | CoT traces sampled per question (default / smoke YAML `2`; paper `5`) |
| `align_retries` | int | Critic repair attempts after a failed mock execution (default / smoke YAML `2`) |
