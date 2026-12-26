# Input data

## `documents.jsonl`

One JSON object per line. Web documents to audit.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Raw webpage text |
| `url` | string | no | Source URL copied through to outputs |

Quick fixture: four pages under `io_data/input_data/documents.jsonl` — a CS-unplugged classroom activity, a tea review, a haiku comment thread, and a 10,001-word dummy page used by the length filter.
