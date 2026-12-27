# Input data

## `documents.jsonl`

One JSON object per line. Domain documents.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Document id copied into chunk rows and QA metadata |
| `text` | string | yes | Document body. Paragraphs are split on blank lines |

Quick fixture: one food-security document `FOOD1` under `io_data/input_data/documents.jsonl`.
