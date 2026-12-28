# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`articles` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `articles` | path | PMC-style article JSONL |
| `xml_articles` | path | Optional PMC-style XML; `<p>` bodies are appended as extra articles |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML `0.2`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `512`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `min_tokens` | int | Minimum paragraph tokens to keep (default / smoke YAML / paper `64`) |
| `edu_threshold` | float | Educational keep threshold (default / smoke YAML / paper `3`) |
| `upsample` | int | Repeat factor for matching BE-Clinical / ClinicalCase / French / All articles (loader default `2`; smoke YAML / paper `10`) |
