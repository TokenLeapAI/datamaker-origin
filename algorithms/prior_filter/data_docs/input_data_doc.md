# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Document / block text |

Quick fixture: eight short rows under `io_data/input_data/documents.jsonl` — three clean prose docs (`clean_essay`, `clean_news`, `clean_science`), spam, gibberish, a short-token list, repeated `the`, and a tiny Python snippet.
