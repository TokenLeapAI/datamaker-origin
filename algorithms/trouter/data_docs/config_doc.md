# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`domains` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `domains` | path | Seed domain JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature for taxonomy / QA (default `0.2`). Judge always uses `0.0`. |
| `max_tokens` | int | Max generation tokens (default `2048`) |
| `reasoning` | string | If truthy, sent as OpenRouter `reasoning.effort` (smoke YAML `none`) |
| `max_domains` | int | Keep the first N domain rows (paper up to 10; smoke YAML `2`) |
| `max_subcategories` | int | Max subcategories kept per domain after parse / critique (paper up to 10; smoke YAML `2`) |
| `max_difficulty` | int | Max difficulty levels kept per subcategory (paper up to 5; smoke YAML `2`) |
| `qa_per_profile` | int | QA pairs requested per difficulty profile (paper 40; smoke YAML `2`) |
| `sim_threshold` | float | Drop a question if MiniLM / Jaccard similarity vs a kept question is **>** this (paper / default `0.9`). `jaccard_threshold` is accepted as an alias. |
| `revise_rounds` | int | Max revise / choice critique rounds per node set (default `2`) |
