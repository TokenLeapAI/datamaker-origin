# Input data

## `docs.jsonl`

One JSON object per line. Grounded passages for conversational QA.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `doc_id` | string | yes | Stable document id |
| `source` | string | no | Optional source tag such as `web` |
| `context` | string | yes | Passage text. Rows shorter than `min_context_chars` after stripping are dropped |

Quick fixture: four web-style passages under `io_data/input_data/docs.jsonl`. `d1`–`d3` are long enough to keep; `d4` is the short-context drop example (`Too short.`).
