# Input data

## `clusters.jsonl`

One JSON object per line. A cluster of topically related articles.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `cluster_id` | string | yes | Stable cluster id |
| `articles` | object[] | yes | At least two articles with `id` and `text` |

Quick fixture: two clusters under `io_data/input_data/clusters.jsonl`. `c1` is a harbor flood-barrier pair; `c2` is a RiverPulse / CascadeAlert pair.
