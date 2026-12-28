# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`docs` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `docs` | path | Source document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Chat temperature (default / smoke YAML / paper `0.6`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `min_tokens` | int | Minimum whitespace tokens after crawl stripping (default / smoke YAML `200`) |
| `max_doc_tokens` | int | Maximum whitespace tokens (default / smoke YAML `4000`) |
| `crawler_sample_rate` | float | Keep probability for `c4` / `commoncrawl` (default / smoke YAML `1.0`) |
| `near_dup_threshold` | float | 5-gram Jaccard drop threshold (default / smoke YAML `0.8`) |
| `min_weighted_score` | float | Seed weighted-score floor (default / smoke YAML / paper `45`) |
| `judge_threshold` | int | Minimum refinement-judge score (default / smoke YAML `4`) |
| `seed` | int | Crawler sampling seed (default / smoke YAML `42`) |
