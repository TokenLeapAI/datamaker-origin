# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`kg`, `schema`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `kg` | path | Knowledge-graph JSON |
| `schema` | path | Target JSON schema |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Generation temperature (default `0.7`) |
| `max_tokens` | int | Max generation tokens (default `1024`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `n_samples` | int | MH subspaces to sample (smoke YAML `3`) |
| `mh_steps` | int | MH steps per chain (smoke YAML `24`) |
| `sample_temp` | float | MH acceptance temperature (smoke YAML `1.5`) |
| `beta` | float | PMI pairwise weight (default `1.0`) |
| `gamma` | float | Loaded MH hyperparameter (default `0.5`) |
| `max_resample` | int | Extra generate/verify attempts after the first failure (smoke YAML `2`) |
| `random_seed` | int | RNG seed for MH sampling (default `7`) |
