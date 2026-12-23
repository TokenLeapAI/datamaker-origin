# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id used for the ref/train split |
| `text` | string | yes | Document text scored by unigram perplexity |

Quick fixture: eight short passages under `io_data/input_data/documents.jsonl` (fluent ML sentences mixed with junk strings).
