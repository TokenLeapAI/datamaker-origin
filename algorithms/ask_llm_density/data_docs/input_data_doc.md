# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Pretraining document text (`{document}` in the Ask-LLM prompt) |

Quick fixture: eight short rows under `io_data/input_data/documents.jsonl` — two clean prose docs, one niche article, a list of decontextualized questions, repeated `the`, spam, and two near-duplicate Python blurbs (`dup_a` / `dup_b`).
