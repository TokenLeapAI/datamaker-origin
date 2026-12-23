# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. All keys are required. Output names (`kept_output`, `filtered_output`, `judgments_output`, `run_log`) must be basenames.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Source document JSONL |
| `blocklist` | path | Keyword CSV (`keyword`, `pos_ratio`, `is_relevant`) |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `kept_output` | filename | Kept-corpus JSONL name |
| `filtered_output` | filename | Filtered-corpus JSONL name |
| `judgments_output` | filename | Per-stage judgment JSONL name |
| `run_log` | filename | Log file name |
| `prompt_classifier` | string | Must be `classifier` (`prompts/classifier.md`) |
| `pos_ratio_threshold` | float | Keep blocklist rows with `pos_ratio` **greater than** this and `is_relevant` true |
| `keyword_count_threshold` | int | Distinct keyword hits needed to escalate (≥1) |
| `model` | string | Provider model id (OpenAI / OpenRouter / etc.) |
| `classifier_temperature` | float | Chat temperature for the classifier |
| `classifier_max_tokens` | int | Max generation tokens for the classifier (≥1) |
| `reasoning` | null/bool/str/int/map | Validated (`max`/`xhigh`/`high`/`medium`/`low`/`minimal`/`none`, or bool/int/map). Unused by this package’s chat calls |
| `workers` | int | Accepted (≥1); the pipeline processes documents serially |
