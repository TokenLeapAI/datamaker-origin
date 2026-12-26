# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents`, `forbidden`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Extracted biomedical paper JSONL |
| `forbidden` | path | Holdout question JSONL used for benchmark exclusion |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Cleanse / question / answer temperature (default / smoke YAML `0.0`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `questions_per_paper` | int | Max evidence elements asked per kept paper (default / smoke YAML `2`). The question prompt may return two questions; the runner keeps the first valid one per element |
| `weak_category` | string | Extra synthesis category (default / smoke YAML `FigQA`) |
| `min_text_length` | int | Loaded from YAML (default `50`); unused by the current runner |
