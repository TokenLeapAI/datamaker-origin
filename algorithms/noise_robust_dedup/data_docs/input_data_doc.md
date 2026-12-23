# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Document text (empty string if missing at embed time) |

Quick fixture: five short news-like lines under `io_data/input_data/documents.jsonl` (`n1`–`n5`), including an OCR-noised duplicate (`n2`) and an abridged/updated rewrite (`n4`) of `n1`.
