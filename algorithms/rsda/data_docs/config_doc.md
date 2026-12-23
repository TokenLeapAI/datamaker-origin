# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`samples` and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `samples` | path | Stale instruction JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `model` | string | Provider model id (default `qwen/qwen3.5-flash-02-23`) |
| `temperature` | float | Renovation chat temperature (default `0.0`; smoke YAML uses `0.2`). Evaluation always uses `0.0`. |
| `max_tokens` | int | Max generation tokens (default `1024`; smoke YAML uses `2048`) |
| `reasoning` | string | If truthy, sent as OpenRouter `reasoning.effort` (smoke YAML `none`) |
| `alpha` | float | Weight on normalized `hpred` in Potential Entropy (paper / default `0.4`) |
| `beta` | float | Weight on normalized strategy gap (paper / default `0.6`) |
| `gamma_ins` | float | Instruction weight in \(S_{gap}\) (default `0.15`) |
| `gamma_inp` | float | Input weight in \(S_{gap}\) (default `0.35`) |
| `gamma_out` | float | Output weight in \(S_{gap}\) (default `0.50`) |
| `tau_percentile` | float | Percentile of \(E_{pot}\) used as noise cutoff \(\tau\) (default `90`) |
| `tau1_percentile` | float | Percentile of \(E_{pot}\) used as renovation floor \(\tau_1\) (default `20`) |
| `delta_ins` | float | Instruction mark fires when `1 - ins_1 > delta_ins` (default `0.10`) |
| `delta_inp` | float | Input mark fires when the best input gap exceeds this (default `0.12`) |
| `delta_out` | float | Output mark fires when the best of `out_1`–`out_3` gaps exceeds this (default `0.10`) |
| `max_renovate` | int | Cap on renovate-stream rows that are rewritten (default `2`; smoke YAML uses `5`). Overflow rows are discarded as `skipped_renovate`. |
