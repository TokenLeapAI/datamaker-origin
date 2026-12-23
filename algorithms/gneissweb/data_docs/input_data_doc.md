# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Extracted web document text |

Quick fixture: eight short rows under `io_data/input_data/documents.jsonl` — education, technology, medical, general news, repeated spam, extreme symbols, and a `dup_source` / `dup_copy` pair that shares a long prefix for the dedup stand-in.
