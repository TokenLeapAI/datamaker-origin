# Input data

## `corpus.jsonl`

One JSON object per line. Raw texts to detoxify.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Stable text id |
| `text` | string | yes | Source sentence or passage |

Quick fixture: three short mildly rude sentences under `io_data/input_data/corpus.jsonl`. They are smoke stand-ins, not the DGHS dump.
