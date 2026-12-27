# Input data

## `contexts.jsonl`

One JSON object per line. Source passages for QA generation.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable context id |
| `context` | string | yes | Source text. Rows with fewer than 20 words are dropped. After that filter, only the first 3 kept rows are used |

Quick fixture: three contexts under `io_data/input_data/contexts.jsonl` — `ctx-1` Harbor City library, `ctx-2` Mira river flood, and `ctx-3` Ridge Path oak planting.
