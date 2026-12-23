# Input data

## `documents.jsonl`

One JSON object per line. Ids must be unique. Both fields are required non-empty strings.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Source document text used for TF-IDF retrieval, synthesis, and judging |

Quick fixture: six short paragraphs under `io_data/input_data/documents.jsonl` covering Transformers / attention, Python lists / sorting, and photosynthesis / chloroplasts.
