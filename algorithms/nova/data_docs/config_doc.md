# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`data` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `data` | path | Instruction JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Sampling temperature (default / smoke YAML `0.7`) |
| `max_tokens` | int | Max generation tokens (loader default `512`; smoke YAML `128`) |
| `reasoning` | string | Loaded from YAML; chat calls currently send OpenRouter `reasoning.effort: none` |
| `sampling_num` | int | Responses sampled per instruction (default / smoke YAML `2`) |
| `keep_ratio` | float | Fraction of mixed-ranked rows to keep (default / smoke YAML `0.4`) |
| `icp_alpha` | float | Diagonal jitter added to the ICP covariance (default / smoke YAML `0.001`) |
| `sei_jaccard` | float | Token Jaccard threshold for SEI equivalence (default / smoke YAML `0.5`) |
| `seed` | int | Loaded and passed to `random.seed`; the current runner does not sample with it (default / smoke YAML `42`) |

Quality judging always uses temperature `0.0`. The keep count is `max(1, ceil(n_rows * keep_ratio))`.
