# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`sentences` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `sentences` | path | Source sentence JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `base_size` | int | BASE prefix length after shuffle (default / smoke YAML `4`; paper ~5% of FULL) |
| `max_size` | int | Target DIVERSE / RANDOM size `S` (default / smoke YAML `8`) |
| `exhaustivities` | int[] | Algorithm 1 `E` schedule (default / smoke YAML `[3, 2, 1]`) |
| `lee_epsilon` | float | Lee sampler entropy margin (default / smoke YAML `0.0`) |
| `lee_traversals` | int | Max Lee passes over the pool (default / smoke YAML `3`) |
| `gd_steps` | int | Gradient-descent sampler steps (default / smoke YAML `8`) |
| `gd_alpha` | float | Binary-membership penalty (default / smoke YAML `1000`) |
| `gd_lr` | float | Gradient-descent learning rate (default / smoke YAML `0.2`) |
| `seed` | int | Shuffle and comparison-sampler seed (default / smoke YAML `7`) |
