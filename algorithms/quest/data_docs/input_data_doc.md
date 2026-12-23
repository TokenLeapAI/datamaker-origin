# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable document id |
| `text` | string | yes | Short document text used for query prediction and packing |

Quick fixture: six short passages under `io_data/input_data/documents.jsonl` (photosynthesis / chlorophyll, Python, Roman roads / concrete).
