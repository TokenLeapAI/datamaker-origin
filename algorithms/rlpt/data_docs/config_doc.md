# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents`, `benchmarks`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Pretraining-style document JSONL |
| `benchmarks` | path | Decontamination benchmark JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | GRM stand-in model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | GRM chat temperature (default `0.0`) |
| `max_tokens` | int | GRM max generation tokens (loader default `512`; smoke YAML uses `256`) |
| `reasoning` | string | If truthy, sent as OpenRouter `reasoning.effort` (smoke YAML `none`) |
| `min_tokens` | int | Minimum next-segment token count (loader default `4`; paper uses `16`) |
| `max_tokens_seg` | int | Maximum next-segment token count (paper / default `256`) |
| `max_context` | int | Maximum context token count (paper / default `2048`) |
| `jaccard_threshold` | float | Near-dup drop threshold on 8-gram Jaccard (default `0.7`) |
