# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable statement id; referenced from other rows’ `deps` |
| `formal` | string | yes | Lean-like formal statement (`{formal}` in the informalize prompt) |
| `deps` | string[] | no | Ids of statements that should be informalized first; missing treated as `[]` |

Quick fixture: four Nat theorems under `io_data/input_data/documents.jsonl` (`t1` has no deps; `t2`/`t3` depend on `t1`; `t4` depends on `t1` and `t2`).
