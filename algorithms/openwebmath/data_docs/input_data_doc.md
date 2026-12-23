# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `domain` | string | yes | Site / host used by the domain blacklist |
| `text` | string | yes | Extracted page text (math markers and wording) |

Quick fixture: five short pages under `io_data/input_data/documents.jsonl` (math StackExchange-style, vacation blog, profile, two near-duplicate arXiv-style lemmas).
