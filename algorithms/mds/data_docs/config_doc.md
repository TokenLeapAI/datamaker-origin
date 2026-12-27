# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`dialogues` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `dialogues` | path | Multi-turn dialogue JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Local-scorer model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Local-scorer temperature (default / smoke YAML `0.0`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `512`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_clusters` | int | K-means bins over trajectory embeddings (loader / smoke YAML `2`; paper `1000`) |
| `retain_ratio` | float | Fraction of each bin kept by global MMR (default / smoke YAML `0.5`) |
| `min_keep_per_cluster` | int | Minimum MMR keep count (default / smoke YAML `1`). Bins with size **≤** this currently yield no MMR candidates |
| `lambda_mmr` | float | MMR tradeoff between bin-anchor similarity and redundancy (default / smoke YAML `0.5`) |
| `tau_form` | float | Drop a candidate when mean `style_match_score` is **<** this (paper / default / smoke YAML `1.0`) |
| `budget` | int | Final dialogue budget, allocated across original bin sizes (default / smoke YAML `4`; paper `10000`) |
| `seed` | int | K-means seed (default / smoke YAML `7`) |
