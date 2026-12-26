# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `fewshot`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed concept-set JSONL |
| `fewshot` | path | Few-shot exemplar JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Generation temperature (paper / default / smoke YAML `1.0`). Quality scoring always uses `0.0`. |
| `max_tokens` | int | Max generation tokens (default `512`). CoT calls use at least `768`. |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `num_to_add` | int | Keywords requested per expansion (paper 1–3; smoke YAML `1`) |
| `n_candidates` | int | Sentences requested per strategy (paper `4`; smoke YAML `2`) |
| `fewshot_k` | int | Exemplars sampled per few-shot call (paper `5`; smoke YAML `2`) |
| `max_words` | int | Drop a candidate longer than this (paper / default `22`) |
| `quality_threshold` | int | Keep scores **≥** this (paper / default `4`) |
| `local_k` | int | Locally diverse sentences kept per concept set (smoke YAML `2`) |
| `final_k` | int | Globally ranked sentences kept (smoke YAML `4`) |
| `random_seed` | int | RNG seed for anchors and few-shot sampling (default `7`) |
