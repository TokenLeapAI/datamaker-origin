# Input data

## `documents.jsonl`

One JSON object per line. Private labeled examples.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable example id |
| `text` | string | yes | Classification text |
| `label` | string | yes | Class label used for subset means and the target-label pick |

Quick fixture: six short labeled headlines under `io_data/input_data/documents.jsonl` (`business`, `sports`, `tech`).
