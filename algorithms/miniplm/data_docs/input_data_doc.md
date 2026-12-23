# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Raw pretraining text (`{text}` in the teacher prompt) |

Quick fixture: eight short docs under `io_data/input_data/documents.jsonl` (`d1`–`d8`) mixing clean LM / distillation prose with spam, repetition, lorem, and malformed fragments.
