# Input data

## `documents.jsonl`

One JSON object per line.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable row id |
| `text` | string | yes | Utterance / comment text |
| `label` | string | yes | Observed (possibly noisy) class label |

Quick fixture: eight short safety-style rows under `io_data/input_data/documents.jsonl` with labels `safe` and `unsafe`. Some rows are intentionally mismatched (noisy) relative to the text.
