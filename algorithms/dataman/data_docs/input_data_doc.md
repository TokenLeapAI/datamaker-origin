# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Document body sent to the annotator |

Quick fixture: six short documents under `io_data/input_data/documents.jsonl` (science / code snippets, spam, lorem ipsum, and a systems sentence).
