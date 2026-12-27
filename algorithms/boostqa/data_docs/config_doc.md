# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `probe`, `benchmark`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed QA / web / book JSONL |
| `probe` | path | Probe MCQ JSONL |
| `benchmark` | path | Benchmark text JSONL used for decontamination |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id used for annotation, probe, synthesis, and refinement (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Synthesis temperature (default / smoke YAML `0.6`). Annotation and probe currently use `0.0` |
| `refine_temperature` | float | Answer-refinement temperature (default / smoke YAML `0.1`) |
| `max_tokens` | int | Max generation tokens (loader default `2048`; smoke YAML `4096`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_expand` | int | Items requested in the synthesis prompt (default / smoke YAML `1`; paper `10`). The runner does not truncate extra parsed objects |
| `sim_threshold` | float | Drop a refined item when token Jaccard vs any benchmark row is **≥** this (default / smoke YAML `0.6`) |
| `ngram` | int | Word n-gram size for benchmark overlap (default / smoke YAML `10`) |
| `seed` | int | Loaded from YAML (default / smoke YAML `7`); the current runner does not consume it |
