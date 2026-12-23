# Input data

## `documents.jsonl`

One JSON object per line. Both fields are required strings.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id (copied to the KG row) |
| `text` | string | yes | Source document text to chunk and extract |

Quick fixture: two short biography-style paragraphs under `io_data/input_data/documents.jsonl` (`doc_ada`, `doc_penicillin`).
