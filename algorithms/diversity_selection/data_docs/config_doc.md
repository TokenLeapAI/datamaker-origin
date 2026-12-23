# Config keys (`quick.yaml`)

Paths are relative to the config file directory unless absolute. `documents`, `reference`, and `output_dir` are required; other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `documents` | path | Candidate document JSONL |
| `reference` | path | Reference document JSONL |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`) |
| `n_clusters` | int | k-means cluster count |
| `iterations` | int | Number of top-cluster visit rounds |
| `top_clusters` | int | Clusters visited each iteration (highest `CS`) |
| `tau` | float | Keep a visited doc when `influence >= tau` |
| `seed` | int | RNG seed for k-means centroid init |
