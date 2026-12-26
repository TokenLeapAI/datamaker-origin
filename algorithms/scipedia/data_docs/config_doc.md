# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents`, `benchmarks`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Scientific document JSONL |
| `benchmarks` | path | Holdout JSONL used only for 20-gram decontamination |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `clean_temperature` | float | Cleaning temperature (default `0.0`) |
| `augment_temperature` | float | Paper-rewrite temperature (default `0.3`) |
| `judge_temperature` | float | Classify / fidelity temperature (default `0.0`) |
| `max_tokens` | int | Max generation tokens (default `1536`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `min_bytes` | int | Drop documents smaller than this many UTF-8 bytes (paper `> 8KB`; smoke YAML `400`) |
| `garbled_threshold` | float | Drop if the garbled-character ratio is **>** this (paper / default `0.50`) |
| `minhash_bands` / `minhash_rows` | int | MinHash-LSH bands and rows (defaults `14` and `8`) |
| `clean_chunk_chars` | int | Cleaning chunk size (smoke YAML `1024`) |
| `augment_chunk_chars` | int | Paper-rewrite chunk size (smoke YAML `800`) |
| `decontam_ngram` | int | Decontamination n-gram size (paper / default `20`) |
| `fidelity_threshold` | float | Keep a paper rewrite if the fidelity score is missing or **≥** this (smoke YAML `7.0`) |
| `random_seed` | int | Loaded from YAML (default `7`); MinHash uses fixed hash seeds |
