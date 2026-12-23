# Input data

## `documents.jsonl`

Pretraining corpus. One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Document text scored and selected |

Quick fixture: eight short passages under `io_data/input_data/documents.jsonl` (useful ML/science text mixed with junk strings).

## `downstream.jsonl`

Downstream guide tasks concatenated into the proxy-score prompt. One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Guide id (loaded; the prompt uses `text`) |
| `text` | string | yes | Downstream task description |

Quick fixture: two guide sentences under `io_data/input_data/downstream.jsonl`.
