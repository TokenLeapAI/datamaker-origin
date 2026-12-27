# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`documents` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Private document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Keyword / rephrase temperature (default / smoke YAML `0.2`). Self-filter currently uses `0.0` |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `512`). Self-filter currently uses `32` |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `keywords_k` | int | Keywords kept per document (default / smoke YAML `4`) |
| `clusters_r` | int | Top noisy-histogram keywords that become clusters (default / smoke YAML `3`) |
| `overlap_l` | int | Max clusters per document (default / smoke YAML `2`) |
| `retrieve_k` | int | Target subset size for the threshold exponential mechanism (default / smoke YAML `2`) |
| `synth_tokens` | int | Max tokens sampled into each synthetic text (default / smoke YAML `40`) |
| `tau` | float | Softmax temperature for token sampling (default / smoke YAML `1.0`) |
| `clip_c` | float | Token-count clip bound (default / smoke YAML `2.0`) |
| `sigma_h` | float | Gaussian noise on the keyword histogram (default / smoke YAML `0.4`) |
| `sigma_mu` | float | Gaussian noise on the cluster embedding sum (the runner sums member vectors and does not divide by cluster size) (default / smoke YAML `0.2`) |
| `eps_theta` | float | Exponential-mechanism budget for the retrieval threshold (default / smoke YAML `0.4`) |
| `task` | string | Downstream task string filled into the self-filter prompt |
| `seed` | int | RNG seed for noise, threshold selection, and token sampling (default / smoke YAML `7`) |
