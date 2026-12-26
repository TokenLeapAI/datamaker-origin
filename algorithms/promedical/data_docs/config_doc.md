# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`instructions`, `bench`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `instructions` | path | Medical instruction JSONL |
| `bench` | path | Held-out instruction JSONL used only for decontamination |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Response-generation temperature (default `0.7`; smoke YAML `0.7`). Difficulty, classify, HITL, and judge use `0.0`; rubric generation uses `0.2`. |
| `max_tokens` | int | Max generation tokens (default `1024`; smoke YAML `2048`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `retention` | float | Algorithm-1 retention ratio τ (paper / default `0.9`) |
| `sim_threshold` | float | Token-cosine cutoff for high-similarity connection counts (default `0.85`) |
| `min_difficulty` / `max_difficulty` | int | Keep window (paper / default `5`–`9`) |
| `n_responses` | int | Candidate answers per instruction (smoke YAML `2`) |
| `random_seed` | int | Loaded from YAML (default `7`); the runner currently does not sample with it |
