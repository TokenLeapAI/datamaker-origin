# Output data

Each run writes `io_data/output_data/run-<timestamp>/`:

| File | Description |
|------|-------------|
| `influences.jsonl` | Per-iteration influence of every member of each visited cluster |
| `kept.jsonl` | Selected candidates |
| `filtered.jsonl` | Candidates not selected |
| `run_summary.json` | Counts, cluster count, final `CS` map |
| `run.log` | Cluster sizes, per-iteration `CS`, KEEP logs |

## `influences.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `iter` | int | 0-based iteration index |
| `cluster` | int | Cluster id |
| `id` | string | Candidate document id |
| `influence` | float | Cosine of the doc vector vs the mean reference vector |

The same id can appear once per iteration if its cluster is visited again.

## `kept.jsonl` / `filtered.jsonl`

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Document id |
| `text` | string | Original document text |
| `influence` | float | Influence proxy computed on the full candidate set at export time |
| `decision` | string | `keep` or `filter` |

## `run_summary.json`

| Field | Type | Description |
|-------|------|-------------|
| `docs` | int | Candidate count |
| `kept` | int | Kept count |
| `clusters` | int | Number of non-empty clusters returned by k-means |
| `CS` | object | Final cluster-score map (keys are cluster ids as strings in JSON) |
