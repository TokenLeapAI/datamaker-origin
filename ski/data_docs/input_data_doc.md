# Input data

## `documents` (JSONL)

One raw knowledge document per line.

| Field | Required | Type | Notes |
|-------|----------|------|-------|
| `id` | yes | string | Unique document id |
| `text` | yes | string | Non-empty article / passage text |

Quick-run fixture: `io_data/input_data/documents.jsonl` (2 short docs; Vivaldi-style + savings-account snippet).

Stand-in for upstream BEIR corpus texts selected via qrels.
