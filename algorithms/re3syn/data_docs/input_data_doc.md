# Input data

## `documents.jsonl`

One JSON object per line. Short documents to retrieve, reorder, and pack.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `doc_id` | string | yes | Stable document id |
| `text` | string | yes | Document text |

Quick fixture: six short documents under `io_data/input_data/documents.jsonl` — three astronomy notes (`d1`–`d3`) and three city / bakery notes (`d4`–`d6`).
