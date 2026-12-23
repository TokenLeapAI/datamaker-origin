# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable example id |
| `context` | string | yes | Source / prefix (`{context}` in the noise prompt) |
| `target` | string | yes | Training target (`{target}` in the noise prompt) |

Quick fixture: six short pairs under `io_data/input_data/documents.jsonl`. Clean examples sit next to mismatched or nonsense targets (wrong capital, garbage arithmetic, boiling point given as freeze temperature).
