# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`seeds`, `corpus`, `rare_diseases`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `seeds` | path | Seed question JSONL |
| `corpus` | path | Medical knowledge JSONL |
| `rare_diseases` | path | JSON list of rare-disease names |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id used for filter, synthesis, and voting (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Synthesis temperature (default / smoke YAML `0.2`). Seed filter currently uses `0.0` |
| `rollout_temperature` | float | Majority-vote rollout temperature (default / smoke YAML `1.0`) |
| `max_tokens` | int | Max generation tokens (default / smoke YAML `1024`). Seed filter currently uses `32` |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `alpha` | float | Rare-disease injection probability (`rho < alpha`) (loader / smoke YAML `0.5`; paper `0.25`) |
| `retrieve_k` | int | Corpus notes retrieved for a rare-disease item (default / smoke YAML `2`; paper `4`) |
| `n_synth` | int | Synthetic questions attempted (default / smoke YAML `3`) |
| `rollouts` | int | Offline answer samples per synthetic question (default / smoke YAML `2`; paper `8`) |
| `seed` | int | RNG seed for seed pairing, rare-disease draws, and retrieval flags (loader default `7`; smoke YAML `5`) |
